#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Dataset Processor Tool - Herramienta avanzada para procesamiento de datasets
===============================================================================

Esta herramienta permite:
1. Convertir datasets en formato COCO a formato YOLO
2. Preparar datasets con estructura no estándar a formato YOLO
3. Fusionar múltiples datasets en uno solo
4. Remapear y unificar clases entre diferentes datasets
5. Distribuir imágenes en splits train/valid/test

Es especialmente útil para trabajar con datasets de daños en vehículos
que utilizan diferentes esquemas de etiquetado.

Autor: Insolite Solutions SL
Versión: 1.1.0
"""

import os
import json
import shutil
import argparse
import yaml
import re
import random
import dataclasses
from tqdm import tqdm
from collections import defaultdict, Counter

import dataset_integrity as di

# Default config, resolved from this file so that it does not depend on the working directory.
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs', 'extended_mapping.yaml')

# Fallback target classes for the legacy single-dataset helpers when the caller passes none.
# The authoritative list (names AND order) lives in configs/extended_mapping.yaml.
DEFAULT_TARGET_CLASSES = [
    "damaged door", "damaged window", "damaged headlight",
    "damaged mirror", "dent", "damaged hood",
    "damaged bumper", "damaged wind shield"
]

DROP = 'drop'  # literal used in the mapping config for "do not learn this class"


def new_label_stats():
    """Counters shared by every label-processing path (they end up in the integrity report)."""
    return {
        'box_lines': 0,
        'polygon_converted': 0,
        'mixed_files': 0,
        'malformed_dropped': 0,
        'zero_area_dropped': 0,
        'class_out_of_range_dropped': 0,
        'class_flow': Counter(),    # (source_class, target_class | None) -> instances
        'class_counts': Counter(),  # target_class -> instances kept
    }


def read_label_lines(path):
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        return f.read().splitlines()


def write_label_lines(path, lines):
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))


def remap_label_lines(lines, src_names, resolved, targets, stats):
    """Normalise and remap the lines of one YOLO label file.

    Every output line is a 5-token box: polygons are converted to their bounding box, so mixed
    box+polygon files can no longer be misparsed by ultralytics. Malformed and zero-area lines,
    classes outside the source's class list and classes mapped to ``None`` (not damage) or to an
    unknown name are dropped and counted in ``stats``.

    Args:
        lines: label file lines.
        src_names: class names of the source dataset (``None``/empty: ids are already indices
            into ``targets``).
        resolved: source class name -> target class name or ``None`` (drop). ``None`` means no
            remapping: class ids are kept as they are.
        targets: ordered target class names.
        stats: dict from ``new_label_stats``.
    """
    boxes, st = di.normalize_label_lines(lines)
    stats['box_lines'] += st['box']
    stats['polygon_converted'] += st['polygon_converted']
    stats['mixed_files'] += st['mixed_file']
    stats['malformed_dropped'] += st['malformed']
    stats['zero_area_dropped'] += st['zero_area']
    targets = list(targets or [])
    out = []
    for cls, cx, cy, w, h in boxes:
        if resolved is None:
            limit = len(src_names) if src_names else (len(targets) if targets else None)
            if limit is not None and cls >= limit:
                stats['class_out_of_range_dropped'] += 1
                continue
            name = src_names[cls] if src_names else (targets[cls] if targets else f'class_{cls}')
            new_id, target_name = cls, name
        elif src_names:
            if cls >= len(src_names):
                stats['class_out_of_range_dropped'] += 1
                continue
            name = src_names[cls]
            mapped = resolved.get(name, name)
            if mapped is None or mapped not in targets:
                stats['class_flow'][(name, None)] += 1
                continue
            new_id, target_name = targets.index(mapped), mapped
        else:
            if cls >= len(targets):
                stats['class_out_of_range_dropped'] += 1
                continue
            name = targets[cls]
            new_id, target_name = cls, name
        stats['class_flow'][(name, target_name)] += 1
        stats['class_counts'][target_name] += 1
        out.append(di.format_yolo_box((new_id, cx, cy, w, h)))
    return out


def convert_bbox_coco_to_yolo(img_width, img_height, bbox):
    """
    Convierte un bounding box del formato COCO [x,y,width,height] al formato YOLO [x_center,y_center,width,height].
    
    Args:
        img_width (int): Ancho de la imagen
        img_height (int): Alto de la imagen
        bbox (list): Bounding box en formato COCO [x,y,width,height]
        
    Returns:
        list: Bounding box en formato YOLO [x_center,y_center,width,height] normalizado de 0 a 1
    """
    x, y, width, height = bbox
    
    # Convertir a coordenadas relativas centrales (formato YOLO)
    x_center = (x + width / 2) / img_width
    y_center = (y + height / 2) / img_height
    width = width / img_width
    height = height / img_height
    
    return [x_center, y_center, width, height]

def get_class_id(category_id, categories, class_mapping, target_classes, allow_new_classes=False):
    """
    Obtiene el ID de clase según el sistema objetivo.
    
    Args:
        category_id (int): ID de categoría en COCO
        categories (list): Lista de categorías del dataset COCO
        class_mapping (dict): Diccionario de mapeo de clases originales a clases objetivo
        target_classes (list): Lista de clases objetivo
        allow_new_classes (bool): Si permitir clases nuevas no definidas en target_classes
        
    Returns:
        int: ID de clase en el sistema objetivo, o None si no se debe incluir
    """
    # Obtener el nombre de la categoría original
    category_name = next((cat["name"] for cat in categories if cat["id"] == category_id), None)
    
    if category_name is None:
        return None
    
    # Usar mapeo personalizado para convertir a nuestras clases
    mapped_class = class_mapping.get(category_name, category_name)
    if mapped_class is None:
        return None  # explicitly dropped (not damage)
    
    # Si la clase mapeada está en nuestras clases objetivo, usarla
    if mapped_class in target_classes:
        return target_classes.index(mapped_class)
    
    # Si permitimos clases nuevas, agregar al final
    if allow_new_classes:
        if mapped_class not in target_classes:
            target_classes.append(mapped_class)
        return target_classes.index(mapped_class)
        
    return None  # Ignorar esta anotación

def validate_mapping_config(cfg):
    """Check the structure of a mapping config; raise ``ValueError`` on the first inconsistency.

    * ``target_classes`` is a non-empty list of unique names;
    * every target is in ``target_classes`` or is the literal ``drop``;
    * a source class appears in only one of ``class_mapping``, ``drop_classes`` and
      ``decisions.*.sources``;
    * every decision choice, and every per-source default, is a target or ``drop``.
    """
    targets = cfg.get('target_classes')
    if not isinstance(targets, list) or not targets or len(set(targets)) != len(targets):
        raise ValueError("target_classes must be a non-empty list of unique names")
    allowed = set(targets) | {DROP}
    class_mapping = cfg.get('class_mapping') or {}
    drop_classes = cfg.get('drop_classes') or []
    decisions = cfg.get('decisions') or {}

    seen = {}

    def claim(source, where):
        if source in seen:
            raise ValueError(
                f"source class {source!r} is listed in more than one place ({seen[source]} and {where})")
        seen[source] = where

    for source, target in class_mapping.items():
        claim(source, 'class_mapping')
        if target not in allowed:
            raise ValueError(f"class_mapping: target {target!r} of {source!r} is not a target class or 'drop'")
    for source in drop_classes:
        claim(source, 'drop_classes')
    for name, decision in decisions.items():
        choices = decision.get('choices') or []
        bad = [c for c in choices if c not in allowed]
        if not choices or bad:
            raise ValueError(f"decision {name!r}: choice(s) {bad or choices!r} are not target classes or 'drop'")
        for source, default in (decision.get('sources') or {}).items():
            claim(source, f"decisions.{name}")
            if default not in choices:
                raise ValueError(
                    f"decision {name!r}: default {default!r} of {source!r} is not one of its choices {choices}")


def parse_decisions(pairs):
    """Turn ``['glass=damaged wind shield', 'scratch=drop']`` into a dict."""
    out = {}
    for pair in pairs or []:
        name, sep, choice = pair.partition('=')
        if not sep or not name.strip() or not choice.strip():
            raise ValueError(f"invalid --decision {pair!r}; expected NAME=CHOICE")
        out[name.strip()] = choice.strip()
    return out


def load_mapping_config(config_path, decisions=None):
    """Load the mapping config and resolve it.

    Args:
        config_path: YAML file (see ``configs/extended_mapping.yaml``). A missing or malformed
            file raises: there is no silent fallback mapping.
        decisions: optional ``{decision_name: choice}`` overrides. A choice applies to every
            source of that decision; without an override each source keeps its default.

    Returns:
        tuple: ``(resolved_mapping, target_classes)``. ``resolved_mapping`` maps a source class
        name to a target class name, or to ``None`` when the class must be dropped (intact
        parts, tyres and every ``drop`` choice).
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"{config_path}: expected a YAML mapping")
    validate_mapping_config(config)

    decisions = dict(decisions or {})
    known = config.get('decisions') or {}
    for name, choice in decisions.items():
        if name not in known:
            raise ValueError(f"unknown decision {name!r}; available: {sorted(known)}")
        if choice not in known[name]['choices']:
            raise ValueError(
                f"{choice!r} is not a valid choice for decision {name!r}; choose from {known[name]['choices']}")

    resolved = dict(config.get('class_mapping') or {})
    for source in config.get('drop_classes') or []:
        resolved[source] = None
    for name, decision in known.items():
        for source, default in (decision.get('sources') or {}).items():
            choice = decisions.get(name, default)
            resolved[source] = None if choice == DROP else choice
    return resolved, list(config['target_classes'])


def damage_dropped_sources(config_path, decisions=None):
    """Source damage classes that a taxonomy decision drops (sorted).

    Intact parts and tyres (``drop_classes``) are not damage and are never listed. Images that
    contained one of these classes must not be kept as clean background: they would teach the
    model that, for example, a crack is "no damage". ``decisions`` are the ``--decision`` overrides.
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    validate_mapping_config(config)
    known = config.get('decisions') or {}
    decisions = dict(decisions or {})
    for name, choice in decisions.items():
        if name not in known:
            raise ValueError(f"unknown decision {name!r}; available: {sorted(known)}")
        if choice not in known[name]['choices']:
            raise ValueError(
                f"{choice!r} is not a valid choice for decision {name!r}; choose from {known[name]['choices']}")
    dropped = []
    for name, decision in known.items():
        for source, default in (decision.get('sources') or {}).items():
            if decisions.get(name, default) == DROP:
                dropped.append(source)
    return sorted(dropped)


def unknown_source_classes(names, resolved, targets):
    """Source class names that the mapping does not mention (in input order).

    A name that is already a target class is accepted as is (an already-unified dataset).
    """
    return [n for n in names if n not in resolved and n not in targets]


def check_source_classes(sources, resolved, targets, allow_unmapped=False):
    """Fail, listing every unknown name of every source, before anything is written.

    Args:
        sources: ``{source_tag: [class names]}``.
        allow_unmapped: only warn; unknown classes are then dropped like ``drop`` classes.
    """
    problems = {tag: unknown_source_classes(names, resolved, targets) for tag, names in sources.items()}
    problems = {tag: names for tag, names in problems.items() if names}
    if not problems:
        return
    detail = '; '.join(f"{tag}: {names}" for tag, names in problems.items())
    if allow_unmapped:
        print(f"WARNING: unmapped source classes will be dropped ({detail})")
        return
    raise ValueError(
        f"unmapped source classes ({detail}). Add them to configs/extended_mapping.yaml "
        "(class_mapping or drop_classes) or pass --allow-unmapped to drop them.")


def convert_dataset(coco_dir, output_dir, class_mapping, target_classes, split_config=None, allow_new_classes=False, include_empty=False):
    """
    Convierte un dataset en formato COCO a formato YOLO.
    
    Args:
        coco_dir (str): Directorio con el dataset en formato COCO
        output_dir (str): Directorio donde se guardará el dataset en formato YOLO
        class_mapping (dict): Diccionario de mapeo de clases
        target_classes (list): Lista de clases objetivo
        split_config (dict): Configuración de splits (opcional)
        allow_new_classes (bool): Si permitir clases no definidas en target_classes
        include_empty (bool): Si incluir imágenes sin anotaciones
    
    Returns:
        dict: Estadísticas de la conversión
    """
    # Crear directorio de salida
    os.makedirs(output_dir, exist_ok=True)
    
    # Crear estructura de directorios para YOLO
    for split in ['train', 'valid', 'test']:
        os.makedirs(os.path.join(output_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, 'labels'), exist_ok=True)
    
    # Detectar los directorios en COCO y mapearlos a splits YOLO
    coco_dirs = {}
    
    # Verificar si es un dataset estándar COCO con subdirectorios train/val/test
    for item in os.listdir(coco_dir):
        item_path = os.path.join(coco_dir, item)
        if not os.path.isdir(item_path):
            continue
            
        if item.startswith('train'):
            coco_dirs['train'] = item
        elif item.startswith('val'):
            coco_dirs['valid'] = item
        elif item.startswith('test'):
            coco_dirs['test'] = item
    
    # Verificar si existe una carpeta de anotaciones (formato COCO estándar)
    anno_folder = os.path.join(coco_dir, 'annotations')
    if os.path.isdir(anno_folder):
        # Buscar archivos de anotaciones en la carpeta annotations
        anno_files = {}
        for f in os.listdir(anno_folder):
            if f.endswith('.json'):
                if 'train' in f:
                    anno_files['train'] = os.path.join(anno_folder, f)
                elif 'val' in f:
                    anno_files['valid'] = os.path.join(anno_folder, f)
                elif 'test' in f:
                    anno_files['test'] = os.path.join(anno_folder, f)
        
        # Si se encontraron archivos de anotaciones estándar, usarlos
        if anno_files:
            print(f"Encontrada estructura COCO estándar con carpeta annotations")
            for split, anno_file in anno_files.items():
                # Intentar determinar el directorio correspondiente
                img_dir = None
                for d in coco_dirs:
                    if d.startswith(split):
                        img_dir = coco_dirs[d]
                        break
                
                if img_dir:
                    print(f"  - Split {split}: usando {anno_file} con imágenes en {img_dir}")
                else:
                    print(f"  - Split {split}: usando {anno_file} (no se encontró un directorio de imágenes específico)")
    
    # Si no se encontraron directorios estándar ni anotaciones, usar el directorio principal
    if not coco_dirs and not (os.path.isdir(anno_folder) and os.listdir(anno_folder)):
        # Buscar archivos de anotaciones en el directorio principal
        anno_files = [f for f in os.listdir(coco_dir) 
                     if f.endswith('.json') and os.path.isfile(os.path.join(coco_dir, f))]
        
        if not anno_files:
            print(f"No se encontraron archivos de anotaciones COCO en {coco_dir}")
            return {}
        
        # Usar el directorio principal para todos los splits si se especifica custom_split
        if split_config:
            for split in ['train', 'valid', 'test']:
                if split in split_config:
                    coco_dirs[split] = ''
        else:
            # Si no hay configuración de split, asignar todo a train
            coco_dirs['train'] = ''
    
    # Estadísticas
    stats = {
        'total_images': 0,
        'total_annotations': 0,
        'class_counts': defaultdict(int),
        'splits': {}
    }
    
    # Procesar cada split
    for yolo_split, coco_split in coco_dirs.items():
        coco_split_path = os.path.join(coco_dir, coco_split)
        
        # Buscar archivo de anotaciones
        anno_file = None
        
        # Primero verificar si hay un archivo en la carpeta annotations
        if os.path.isdir(anno_folder):
            for f in os.listdir(anno_folder):
                if f.endswith('.json') and (
                    (yolo_split == 'train' and 'train' in f) or
                    (yolo_split == 'valid' and ('val' in f or 'valid' in f)) or
                    (yolo_split == 'test' and 'test' in f)
                ):
                    anno_file = os.path.join(anno_folder, f)
                    break
        
        # Si no se encontró en annotations, buscar en el directorio del split
        if not anno_file and os.path.isdir(coco_split_path):
            anno_files = [f for f in os.listdir(coco_split_path) 
                         if f.endswith('.json') and os.path.isfile(os.path.join(coco_split_path, f))]
            if anno_files:
                anno_file = os.path.join(coco_split_path, anno_files[0])
        
        # Si aún no se encuentra, buscar en el directorio principal
        if not anno_file:
            anno_files = [f for f in os.listdir(coco_dir) 
                         if f.startswith(coco_split) and f.endswith('.json')]
            if anno_files:
                anno_file = os.path.join(coco_dir, anno_files[0])
            elif coco_split == '':
                # Si es el directorio principal, usar cualquier archivo de anotaciones
                anno_files = [f for f in os.listdir(coco_dir) 
                             if f.endswith('.json') and os.path.isfile(os.path.join(coco_dir, f))]
                if anno_files:
                    anno_file = os.path.join(coco_dir, anno_files[0])
        
        if not anno_file:
            print(f"No se encontró archivo de anotaciones para split {yolo_split}")
            continue
        
        print(f"Procesando split {yolo_split} con anotaciones de {anno_file}")
        
        # Cargar anotaciones COCO
        with open(anno_file, 'r') as f:
            coco_data = json.load(f)
        
        images = coco_data['images']
        annotations = coco_data['annotations']
        categories = coco_data['categories']
        
        # Organizar anotaciones por imagen
        annotations_by_image = defaultdict(list)
        for ann in annotations:
            annotations_by_image[ann['image_id']].append(ann)
        
        # Estadísticas del split
        split_images = 0
        split_annotations = 0
        
        # Procesar cada imagen
        for img in tqdm(images, desc=f"Convirtiendo {yolo_split}"):
            img_id = img['id']
            img_file = img['file_name']
            img_width = img['width']
            img_height = img['height']
            
            # Si la imagen no tiene anotaciones, puede ser opcional incluirla
            if img_id not in annotations_by_image and not include_empty:
                continue
            
            # Determinar ruta de la imagen original
            if os.path.isdir(coco_split_path):
                # Buscar la imagen en el directorio del split
                img_dirs = ['images', 'JPEGImages', '']
                img_found = False
                for img_dir in img_dirs:
                    src_img_path = os.path.join(coco_split_path, img_dir, img_file)
                    if os.path.exists(src_img_path):
                        img_found = True
                        break
                
                if not img_found:
                    print(f"No se encontró la imagen {img_file} en {coco_split_path}")
                    continue
            else:
                # Buscar la imagen en el directorio principal o en subdirectorios comunes
                img_dirs = ['images', 'JPEGImages', '']
                img_found = False
                for img_dir in img_dirs:
                    src_img_path = os.path.join(coco_dir, img_dir, img_file)
                    if os.path.exists(src_img_path):
                        img_found = True
                        break
                
                if not img_found:
                    print(f"No se encontró la imagen {img_file} en {coco_dir}")
                    continue
            
            # Determinar destino de la imagen
            dst_img_path = os.path.join(output_dir, yolo_split, 'images', os.path.basename(img_file))
            
            # Copiar imagen
            shutil.copy2(src_img_path, dst_img_path)
            
            # Incrementar contadores
            split_images += 1
            stats['total_images'] += 1
            
            # Preparar archivo de etiquetas
            label_file = os.path.splitext(os.path.basename(img_file))[0] + '.txt'
            dst_label_path = os.path.join(output_dir, yolo_split, 'labels', label_file)
            
            # Convertir anotaciones a formato YOLO
            yolo_annotations = []
            for ann in annotations_by_image[img_id]:
                category_id = ann['category_id']
                bbox = ann['bbox']  # Formato COCO: [x,y,width,height]
                
                # Obtener ID de clase según nuestro sistema
                class_id = get_class_id(category_id, categories, class_mapping, target_classes, allow_new_classes)
                if class_id is None:
                    continue  # Ignorar clases que no están en nuestro sistema
                
                # Convertir bbox a formato YOLO
                yolo_bbox = convert_bbox_coco_to_yolo(img_width, img_height, bbox)
                
                # Guardar anotación YOLO: class_id, x_center, y_center, width, height
                yolo_annotation = f"{class_id} {yolo_bbox[0]:.6f} {yolo_bbox[1]:.6f} {yolo_bbox[2]:.6f} {yolo_bbox[3]:.6f}"
                yolo_annotations.append(yolo_annotation)
                
                # Contar clases
                class_name = target_classes[class_id]
                stats['class_counts'][class_name] += 1
                
                stats['total_annotations'] += 1
                split_annotations += 1
            
            # Escribir anotaciones YOLO a archivo
            with open(dst_label_path, 'w') as f:
                f.write('\n'.join(yolo_annotations))
        
        print(f"Split {yolo_split}: {split_images} imágenes, {split_annotations} anotaciones")
        stats['splits'][yolo_split] = {'images': split_images, 'annotations': split_annotations}
    
    # Crear archivo data.yaml
    yaml_content = f"""train: {os.path.join(output_dir, 'train', 'images')}
val: {os.path.join(output_dir, 'valid', 'images')}
test: {os.path.join(output_dir, 'test', 'images')}
nc: {len(target_classes)}
names: {target_classes}
"""
    
    with open(os.path.join(output_dir, 'data.yaml'), 'w') as f:
        f.write(yaml_content)
    
    # Imprimir resumen
    print("\nResumen de la conversión:")
    print(f"Total de imágenes: {stats['total_images']}")
    print(f"Total de anotaciones: {stats['total_annotations']}")
    print("\nConteo de clases:")
    for cls, count in sorted(stats['class_counts'].items(), key=lambda x: x[1], reverse=True):
        print(f"- {cls}: {count}")
    
    print(f"\nDataset convertido guardado en: {output_dir}")
    
    return stats

def convert_coco_to_yolo(coco_dir, output_dir, class_mapping=None, target_classes=None, sample_size=0, seed=0):
    """
    Convierte un dataset en formato COCO a formato YOLO.
    
    Args:
        coco_dir (str): Directorio con el dataset en formato COCO
        output_dir (str): Directorio donde se guardará el dataset en formato YOLO
        class_mapping (dict): Mapeo de clases COCO a clases unificadas
        target_classes (list): Lista de clases en el formato unificado
        sample_size (int): Número de imágenes a incluir por split (0 = todas)
    
    Returns:
        dict: Estadísticas del proceso
    """
    print(f"\n=== Convirtiendo dataset COCO a YOLO ===")
    print(f"Directorio COCO: {coco_dir}")
    print(f"Directorio de salida: {output_dir}")
    
    # Verificar que existe el directorio de anotaciones
    annotations_dir = os.path.join(coco_dir, 'annotations')
    if not os.path.exists(annotations_dir):
        print(f"⚠️ No se encontró el directorio de anotaciones: {annotations_dir}")
        return None
    
    # Buscar archivos de anotaciones
    annotation_files = [f for f in os.listdir(annotations_dir) if f.endswith('.json')]
    if not annotation_files:
        print(f"⚠️ No se encontraron archivos de anotaciones en: {annotations_dir}")
        return None
    
    # Crear directorios de salida
    os.makedirs(output_dir, exist_ok=True)
    
    for split in ['train', 'valid', 'test']:
        os.makedirs(os.path.join(output_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, 'labels'), exist_ok=True)
    
    # Detectar qué splits están disponibles
    available_splits = []
    split_info = {}  # {split: {'annotation_file': file, 'images_dir': dir}}
    
    # Paso 1: Buscar archivos de anotaciones para cada split
    for ann_file in annotation_files:
        # Buscar patrones como "instances_train2017.json"
        if 'train' in ann_file:
            if 'train' not in split_info:
                split_info['train'] = {'annotation_file': ann_file}
                if 'train' not in available_splits:
                    available_splits.append('train')
        elif 'val' in ann_file:
            if 'valid' not in split_info:
                split_info['valid'] = {'annotation_file': ann_file}
                if 'valid' not in available_splits:
                    available_splits.append('valid')
        elif 'test' in ann_file:
            if 'test' not in split_info:
                split_info['test'] = {'annotation_file': ann_file}
                if 'test' not in available_splits:
                    available_splits.append('test')
    
    # Paso 2: Buscar directorios de imágenes para cada split - formatos comunes
    for d in os.listdir(coco_dir):
        dir_path = os.path.join(coco_dir, d)
        if os.path.isdir(dir_path) and d != 'annotations':
            # Formatos comunes: train2017, val2017, test2017, train, val, valid, test
            if 'train' in d.lower():
                split_info.setdefault('train', {})['images_dir'] = dir_path
                if 'train' not in available_splits:
                    available_splits.append('train')
            elif 'val' in d.lower():
                split_info.setdefault('valid', {})['images_dir'] = dir_path
                if 'valid' not in available_splits:
                    available_splits.append('valid')
            elif 'test' in d.lower():
                split_info.setdefault('test', {})['images_dir'] = dir_path
                if 'test' not in available_splits:
                    available_splits.append('test')
    
    # Si no encontramos splits específicos, usar defaults
    if not available_splits:
        available_splits.append('train')
        split_info['train'] = {'annotation_file': annotation_files[0]}
    
    # Cargar categorías COCO para crear el mapeo
    coco_categories = []
    coco_to_yolo_mapping = {}
    
    # Intentar cargar de cualquier archivo de anotaciones disponible
    for ann_file in annotation_files:
        try:
            with open(os.path.join(annotations_dir, ann_file), 'r') as f:
                coco_data = json.load(f)
                if 'categories' in coco_data:
                    coco_categories = coco_data['categories']
                    break
        except Exception as e:
            print(f"Error al cargar {ann_file}: {e}")
            continue
    
    # Si no se encontraron categorías, usar valores por defecto
    if not coco_categories:
        print("⚠️ No se encontraron categorías en los archivos COCO")
        if target_classes:
            print(f"Usando clases objetivo proporcionadas: {target_classes}")
        else:
            print("No hay información de clases disponible")
            return None
    
    # Crear mapeo de categorías COCO a clases YOLO
    coco_class_names = []
    for cat in coco_categories:
        cat_id = cat['id']
        cat_name = cat['name']
        coco_class_names.append(cat_name)
        
        # Si tenemos mapeo de clases, aplicarlo
        if class_mapping and target_classes:
            mapped_name = class_mapping.get(cat_name, cat_name)
            if mapped_name in target_classes:
                coco_to_yolo_mapping[cat_id] = target_classes.index(mapped_name)
        else:
            # Mapeo 1:1 (el índice en la lista será el ID en YOLO)
            coco_to_yolo_mapping[cat_id] = len(coco_to_yolo_mapping)
    
    # Si no hay target_classes, usar las categorías COCO
    if not target_classes:
        target_classes = coco_class_names
    
    total_images = 0
    class_counts = Counter()
    
    # Procesar cada split
    for split in available_splits:
        if split not in split_info:
            print(f"Información incompleta para split {split}, omitiendo")
            continue
            
        split_data = split_info[split]
        
        # Verificar si tenemos archivo de anotaciones
        if 'annotation_file' not in split_data:
            print(f"No se encontró archivo de anotaciones para {split}, omitiendo")
            continue
            
        # Cargar anotaciones
        ann_file = split_data['annotation_file']
        try:
            with open(os.path.join(annotations_dir, ann_file), 'r') as f:
                coco_data = json.load(f)
        except Exception as e:
            print(f"Error al cargar {ann_file}: {e}")
            continue
        
        # Verificar estructura de datos COCO
        if 'images' not in coco_data or 'annotations' not in coco_data:
            print(f"Estructura COCO inválida en {ann_file}")
            continue
        
        # Verificar directorio de imágenes
        if 'images_dir' not in split_data:
            # Buscar imágenes en directorio con el mismo nombre que el split
            candidate_dirs = []
            for name_pattern in [f"{split}", f"{split}2017", f"{split}2019", f"{split}2020", f"{split}2021", f"{split}2022", f"{split}2023"]:
                if split == 'valid':  # También probar con "val"
                    name_pattern = name_pattern.replace('valid', 'val')
                img_dir = os.path.join(coco_dir, name_pattern)
                if os.path.exists(img_dir) and os.path.isdir(img_dir):
                    candidate_dirs.append(img_dir)
            
            if candidate_dirs:
                split_data['images_dir'] = candidate_dirs[0]
            else:
                print(f"No se encontró directorio de imágenes para {split}")
                continue
        
        images_dir = split_data['images_dir']
        print(f"Procesando split: {split}")
        print(f"  Directorio de imágenes: {images_dir}")
        print(f"  Archivo de anotaciones: {os.path.join(annotations_dir, ann_file)}")
        
        # Crear mapeo de ID a imagen
        image_id_to_file = {}
        for img_info in coco_data['images']:
            image_id_to_file[img_info['id']] = {
                'file_name': img_info['file_name'],
                'width': img_info['width'],
                'height': img_info['height']
            }
        
        # Organizar anotaciones por ID de imagen
        image_annotations = defaultdict(list)
        for anno in coco_data['annotations']:
            image_id = anno['image_id']
            image_annotations[image_id].append(anno)
        
        # Procesar cada imagen
        image_ids = list(image_id_to_file.keys())
        
        # Limitar número de imágenes si es necesario
        if sample_size > 0 and len(image_ids) > sample_size:
            image_ids = random.Random(seed).sample(image_ids, sample_size)
        
        # Mostrar progreso
        for image_id in tqdm(image_ids, desc=f"Procesando {split}", unit="img"):
            img_info = image_id_to_file[image_id]
            img_file = img_info['file_name']
            img_width = img_info['width']
            img_height = img_info['height']
            
            # Rutas de origen
            img_src_path = os.path.join(images_dir, img_file)
            
            # En caso de que la imagen esté en un subdirectorio
            if not os.path.exists(img_src_path):
                # Buscar la imagen en subdirectorios
                for root, _, files in os.walk(images_dir):
                    if img_file in files:
                        img_src_path = os.path.join(root, img_file)
                        break
            
            if not os.path.exists(img_src_path):
                continue  # Saltar esta imagen si no se encuentra
                
            # Obtener nombre base para etiqueta
            img_basename = os.path.splitext(os.path.basename(img_file))[0]
            label_file = f"{img_basename}.txt"
            
            # Rutas de destino
            img_dst_path = os.path.join(output_dir, split, 'images', os.path.basename(img_file))
            label_dst_path = os.path.join(output_dir, split, 'labels', label_file)
            
            # Copiar imagen
            shutil.copy2(img_src_path, img_dst_path)
            
            # Procesar anotaciones
            annos = image_annotations.get(image_id, [])
            with open(label_dst_path, 'w') as f:
                for anno in annos:
                    # Solo procesar anotaciones de tipo bbox
                    if 'bbox' not in anno:
                        continue
                        
                    # Obtener categoría y verificar mapeo
                    cat_id = anno['category_id']
                    if cat_id not in coco_to_yolo_mapping:
                        continue
                        
                    # Mapear a clase YOLO
                    yolo_class_id = coco_to_yolo_mapping[cat_id]
                    
                    # Convertir bbox COCO a formato YOLO
                    x, y, width, height = anno['bbox']
                    x_center = (x + width / 2) / img_width
                    y_center = (y + height / 2) / img_height
                    width = width / img_width
                    height = height / img_height
                    
                    # Escribir línea en formato YOLO
                    f.write(f"{yolo_class_id} {x_center} {y_center} {width} {height}\n")
                    
                    # Actualizar conteo de clases
                    if target_classes and yolo_class_id < len(target_classes):
                        class_name = target_classes[yolo_class_id]
                        class_counts[class_name] += 1
            
            total_images += 1
    
    # Mostrar resumen
    print("\nConversión completada:")
    print(f"Total de imágenes: {total_images}")
    print("Conteo de clases:")
    for cls, count in class_counts.items():
        print(f"- {cls}: {count}")
    
    # Crear archivo data.yaml
    with open(os.path.join(output_dir, 'data.yaml'), 'w') as f:
        yaml_content = {
            'train': './train/images',
            'val': './valid/images',
            'test': './test/images',
            'nc': len(target_classes),
            'names': target_classes
        }
        yaml.dump(yaml_content, f, sort_keys=False)
    
    return {
        'total_images': total_images,
        'total_annotations': sum(class_counts.values()),
        'class_counts': dict(class_counts)
    }

SPLITS = ('train', 'valid', 'test')
MANIFEST_HEADER = ['out_path', 'source', 'source_split', 'source_path', 'md5', 'phash_hex',
                   'group_id', 'split', 'status', 'reason']


def _class_names(names):
    """data.yaml ``names`` (list or {id: name}) as an ordered list."""
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=int)]
    return list(names)


def _read_source_names(source_dir):
    yaml_file = os.path.join(source_dir, 'data.yaml')
    if not os.path.isfile(yaml_file):
        raise ValueError(f"{source_dir}: data.yaml with class names is required")
    with open(yaml_file, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}
    if 'names' not in data:
        raise ValueError(f"{yaml_file}: no 'names' entry")
    return _class_names(data['names'])


def _source_tags(input_dirs, source_names):
    """Unique, filename-safe tag per source (explicit names or the sanitised directory name)."""
    if source_names:
        tags = list(source_names)
        if len(tags) != len(input_dirs):
            raise ValueError("--source-names must give one name per input directory")
    else:
        tags = [os.path.basename(os.path.normpath(d)) for d in input_dirs]
    tags = [re.sub(r'[^A-Za-z0-9._-]', '_', t) for t in tags]
    if len(set(tags)) != len(tags) or not all(tags):
        raise ValueError(f"source names must be unique and non-empty, got {tags}")
    return tags


def _collect_items(tags, input_dirs, include_unlabeled):
    """Images of every source as ``di.Item`` objects, plus their label paths and skip counters.

    Standard (``<split>/images``, ``val`` accepted), inverted (``images/<split>``) and flat
    (``images/`` + ``labels/``) layouts are read. A source that contributes no image is an error:
    it would otherwise silently vanish from the dataset.
    """
    items, label_paths = [], {}
    inputs = {}
    for tag, source_dir in zip(tags, input_dirs):
        found = di.discover_yolo_layout(source_dir, SPLITS)
        info = {'path': os.path.abspath(source_dir), 'layout': found.layout, 'images': 0,
                'without_label_skipped': 0, 'unreadable': 0}
        if found.unrecognized:
            info['unrecognized_dirs'] = found.unrecognized
            print(f"WARNING: source {tag!r}: image folders not recognised as a split are ignored: {found.unrecognized}")
        for split, img_path, label in found.entries:
            if label is None and not include_unlabeled:
                info['without_label_skipped'] += 1
                continue
            info['images'] += 1
            label_paths[len(items)] = label
            items.append(di.Item(tag, split, img_path))
        if info['images'] == 0:
            hint = ''
            if found.entries:
                hint = (f" ({info['without_label_skipped']} images were found but none has a label file; "
                        "use --include-unlabeled to keep them as background)")
            elif found.unrecognized:
                hint = f" (image folders not recognised as a split: {found.unrecognized})"
            raise ValueError(
                f"source {tag!r} ({source_dir}) contributes 0 images{hint}. Expected <split>/images, "
                "images/<split> or a flat images/ + labels/ layout, with train/valid(val)/test split names.")
        inputs[tag] = info
    return items, label_paths, inputs


def _output_names(items, kept):
    """Output file name per kept item: ``<source>__<file>``; clashes get the source split too."""
    proposed = {i: f"{items[i].source}__{items[i].filename}" for i in kept}
    count = Counter(proposed.values())
    for i in kept:
        if count[proposed[i]] > 1:
            proposed[i] = f"{items[i].source}__{items[i].split}__{items[i].filename}"
    return proposed


def _drop_damage_images(readable, live, grouping, per_item, labels, classes):
    """Remove images (and all copies of their photo) that contained a dropped damage class.

    Runs after deduplication and before the split. Returns the numbers for the report.
    """
    classes = set(classes or [])
    info = {'policy': 'drop_image' if classes else 'background', 'classes': sorted(classes), 'images_dropped': 0,
            'directly_flagged': 0, 'copies_dropped_with_photo': 0, 'by_class': {}, 'background_only': 0,
            'with_other_boxes': 0}
    if not classes:
        return info
    hits = {}
    for k in range(len(readable)):
        found = {name for (name, target) in per_item[live[k]][0]['class_flow'] if target is None and name in classes}
        if found:
            hits[k] = found
    photo_hits = {}
    for k, found in hits.items():
        photo_hits.setdefault(grouping.photo_of[k], set()).update(found)
    for k in range(len(readable)):
        if not grouping.keep[k] or grouping.photo_of[k] not in photo_hits:
            continue
        direct = k in hits
        grouping.keep[k] = False
        grouping.drop_reason[k] = 'damage_class_dropped:' + ','.join(sorted(photo_hits[grouping.photo_of[k]]))
        info['images_dropped'] += 1
        if direct:
            info['directly_flagged'] += 1
            for name in hits[k]:
                info['by_class'][name] = info['by_class'].get(name, 0) + 1
            info['background_only' if not labels[live[k]] else 'with_other_boxes'] += 1
        else:
            info['copies_dropped_with_photo'] += 1
    info['by_class'] = dict(sorted(info['by_class'].items()))
    return info


def merge_datasets(input_dirs, output_dir, class_mapping, target_classes, split_config=None, use_remapping=False,
                   *, source_names=None, integrity=None, keep_emptied=True, include_unlabeled=False,
                   overwrite=False, workers=0, allow_unmapped=False, report_extras=None, drop_image_classes=None):
    """Merge several YOLO datasets into one leakage-free dataset.

    Images are fingerprinted (MD5 + perceptual hash), cross-source copies are dropped, and the
    remaining images are split by *group* (every augmentation or copy of a photo stays in one
    split) with a seeded, order-independent assignment. Inputs are never modified; the output
    gets ``<split>/images|labels``, ``data.yaml``, ``splits/*.txt``, ``manifest.csv`` and
    ``integrity_report.json``.

    Args:
        input_dirs: YOLO datasets (``<split>/images``, ``<split>/labels``, ``data.yaml``). Feed RAW
            sources: pre-mapped copies would bake the mapping in before this tool can validate it.
        output_dir: new (or previously generated, with ``overwrite``) directory.
        class_mapping: resolved mapping from ``load_mapping_config``.
        target_classes: ordered target class names.
        split_config: ``{'train': .., 'valid': .., 'test': ..}`` ratios (``resplit`` mode).
        use_remapping: map source classes to ``target_classes``; required unless every source has
            identical ``names``.
        source_names: one tag per input; defaults to the sanitised directory names.
        integrity: ``dataset_integrity.IntegrityConfig`` (seed, thresholds, split mode, priority).
        keep_emptied: keep images whose boxes were all removed by the mapping as background.
        include_unlabeled: keep images without a label file as background.
        overwrite: replace the generated files of a previous run in ``output_dir``.
        workers: processes used for fingerprinting (0 = serial).
        allow_unmapped: drop unknown source classes instead of failing.
        report_extras: extra entries for ``params`` in the report.
        drop_image_classes: source class names (damage classes dropped by a decision, see
            ``damage_dropped_sources``). Every image that contained one, and every copy of that
            photo, is left out instead of being kept as background. ``None``/empty: off.

    Returns:
        dict: legacy-style statistics plus the full ``report``.
    """
    input_dirs = [str(d) for d in input_dirs]
    if not input_dirs:
        raise ValueError("at least one input dataset is required")
    cfg = dataclasses.replace(integrity) if integrity else di.IntegrityConfig()
    if split_config:
        cfg.ratios = tuple(split_config[name] for name in SPLITS)
    tags = _source_tags(input_dirs, source_names)
    if not cfg.source_priority:
        cfg.source_priority = list(tags)
    for rule_source, _pattern, rule_name in cfg.family_rules:
        if rule_source != '*' and rule_source not in tags:
            raise ValueError(f"family rule {rule_name!r} refers to unknown source {rule_source!r}; sources: {tags}")

    # classes first: nothing is touched on disk before this passes
    src_classes = {tag: _read_source_names(d) for tag, d in zip(tags, input_dirs)}
    targets = list(target_classes or [])
    if use_remapping:
        if not class_mapping or not targets:
            raise ValueError("use_remapping needs a class mapping and target classes")
        check_source_classes(src_classes, class_mapping, targets, allow_unmapped)
        resolved = class_mapping
    else:
        if len({tuple(v) for v in src_classes.values()}) > 1:
            raise ValueError("sources have different class names: use --use-remapping to unify them")
        resolved = None
        targets = next(iter(src_classes.values()))
    if not overwrite:
        di.check_output_dir(output_dir, input_dirs, overwrite=False)

    print("Collecting images...")
    items, label_paths, inputs = _collect_items(tags, input_dirs, include_unlabeled)

    # labels of every image (kept or not): needed to find images emptied by the mapping
    labels, per_item = {}, {}
    for i, item in enumerate(items):
        stats_i = new_label_stats()
        lines = read_label_lines(label_paths[i]) if label_paths[i] else []
        labels[i] = remap_label_lines(lines, src_classes[item.source], resolved, targets, stats_i)
        per_item[i] = (stats_i, bool([ln for ln in lines if ln.strip()]) and not labels[i])
    emptied = {i for i, (_, was_emptied) in per_item.items() if was_emptied}
    candidates = [i for i in range(len(items)) if keep_emptied or i not in emptied]

    print(f"Fingerprinting {len(candidates)} images...")
    work = [items[i] for i in candidates]
    readable, unreadable = di.fingerprint_items(work, workers=workers)
    for it in unreadable:
        inputs[it.source]['unreadable'] += 1
    for tag in tags:
        if inputs[tag]['unreadable'] == inputs[tag]['images']:
            raise ValueError(f"source {tag!r} contributes 0 readable images ({inputs[tag]['images']} unreadable)")
    index_of = {id(items[i]): i for i in candidates}
    live = [index_of[id(it)] for it in readable]            # indices into `items`, in `readable` order

    grouping = di.build_groups(readable, cfg, workers=workers)
    damage_drop = _drop_damage_images(readable, live, grouping, per_item, labels, drop_image_classes)
    split_of_local = di.assign_splits(readable, grouping, cfg.split_mode, cfg.ratios, cfg.seed, SPLITS,
                                      max_group_size=cfg.max_group_size)
    leakage = di.leakage_report(readable, split_of_local, cfg)
    leaked = {s: r for s, r in leakage.items() if r['any'] > 0}
    if leaked:
        raise RuntimeError(f"BUG: the split leaks between train and held-out sets: {leaked}")

    kept_local = sorted(split_of_local, key=lambda k: readable[k].sort_key)
    names = _output_names(readable, kept_local)
    kept_global = {k: live[k] for k in kept_local}

    di.check_output_dir(output_dir, input_dirs, overwrite)
    for split in SPLITS:
        os.makedirs(os.path.join(output_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, 'labels'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'splits'), exist_ok=True)

    totals = new_label_stats()
    class_hist = {s: Counter() for s in SPLITS}
    no_boxes = {s: 0 for s in SPLITS}
    split_lists = {s: [] for s in SPLITS}
    flow = Counter()
    for k in tqdm(kept_local, desc="Writing dataset", disable=None):
        item, split, gi = readable[k], split_of_local[k], kept_global[k]
        out_name = names[k]
        shutil.copyfile(item.path, os.path.join(output_dir, split, 'images', out_name))
        write_label_lines(os.path.join(output_dir, split, 'labels', os.path.splitext(out_name)[0] + '.txt'), labels[gi])
        split_lists[split].append(f"{split}/images/{out_name}")
        stats_i = per_item[gi][0]
        for key in ('box_lines', 'polygon_converted', 'mixed_files', 'malformed_dropped',
                    'zero_area_dropped', 'class_out_of_range_dropped'):
            totals[key] += stats_i[key]
        for (src_cls, tgt), n in stats_i['class_flow'].items():
            flow[(item.source, src_cls, tgt)] += n
        for line in labels[gi]:
            class_hist[split][targets[int(line.split()[0])]] += 1
        no_boxes[split] += 0 if labels[gi] else 1

    for split in SPLITS:
        with open(os.path.join(output_dir, 'splits', f'{split}.txt'), 'w', encoding='utf-8') as f:
            f.write(''.join(f"{p}\n" for p in sorted(split_lists[split])))

    abs_out = os.path.abspath(output_dir)
    with open(os.path.join(output_dir, 'data.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump({'path': abs_out, 'train': 'train/images', 'val': 'valid/images', 'test': 'test/images',
                        'nc': len(targets), 'names': list(targets)}, f, sort_keys=False, allow_unicode=True)

    # manifest: every readable image, kept or dropped
    rows = []
    for k in sorted(range(len(readable)), key=lambda q: readable[q].sort_key):
        item = readable[k]
        base = [item.source, item.split, item.path, item.md5, f"{item.phash:016x}", grouping.group_of[k]]
        if k in split_of_local:
            rel = f"{split_of_local[k]}/images/{names[k]}"
            rows.append([rel] + base + [split_of_local[k], 'kept', ''])
        else:
            status = 'dropped_damage_class' if grouping.drop_reason[k].startswith('damage_class_dropped') else 'dropped_dup'
            rows.append([''] + base + ['', status, grouping.drop_reason[k]])
    for i in sorted(emptied, key=lambda q: items[q].sort_key):
        if not keep_emptied:
            it = items[i]
            rows.append(['', it.source, it.split, it.path, '', '', '', '', 'dropped_emptied', 'all boxes removed by the mapping'])
    di.write_csv(os.path.join(output_dir, 'manifest.csv'), MANIFEST_HEADER, rows)

    # informational: same photo, different class sets
    def class_set(k):
        return tuple(sorted({int(line.split()[0]) for line in labels[live[k]]}))
    conflicts = di.find_label_conflicts(readable, grouping, class_set)
    split_counts = {s: len(split_lists[s]) for s in SPLITS}
    size_hist = grouping.stats['group_size_hist']
    report = {
        'params': dict(cfg.to_dict(), source_names=tags, split_names=list(SPLITS), use_remapping=bool(use_remapping),
                       keep_emptied=keep_emptied, include_unlabeled=include_unlabeled, allow_unmapped=allow_unmapped,
                       tool_version=di.__version__, **(report_extras or {})),
        'inputs': inputs,
        'labels': {
            'box_lines': totals['box_lines'], 'polygon_converted': totals['polygon_converted'],
            'mixed_files': totals['mixed_files'], 'malformed_dropped': totals['malformed_dropped'],
            'zero_area_dropped': totals['zero_area_dropped'],
            'class_out_of_range_dropped': totals['class_out_of_range_dropped'],
        },
        'class_flow': [{'source': s, 'source_class': c, 'target': t, 'count': n}
                       for (s, c, t), n in sorted(flow.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2])))],
        'dedup': {
            'dropped_total': grouping.stats['dropped_total'],
            'dropped_by_source': grouping.stats['dropped_by_source'],
            'cross_source_stem_groups': grouping.stats['cross_source_stem_groups'],
            'cross_source_near_identical_links': grouping.stats['cross_source_near_identical_links'],
            'exact_md5_extra_files': grouping.stats['exact_md5_extra_files'],
        },
        'groups': {'count': grouping.stats['groups'], 'max_size': grouping.stats['max_group_size'], 'size_hist': size_hist,
                   'orb': grouping.stats['orb'], 'mirror_unconfirmed_grouped': grouping.stats['phash_mirror_unconfirmed'],
                   'families': grouping.stats['families'],
                   'oversize': di.oversize_report(readable, grouping, cfg.max_group_size)},
        'split_counts': split_counts,
        'class_hist': {s: dict(sorted(class_hist[s].items())) for s in SPLITS},
        'images_without_boxes': no_boxes,
        'emptied_by_mapping': sum(1 for k in kept_local if live[k] in emptied),
        'damage_drop': damage_drop,
        'label_conflicts': {'components': len(conflicts),
                            'examples': [[readable[m].path for m in c['members']] for c in conflicts[:10]]},
        'leakage': leakage,
    }
    with open(os.path.join(output_dir, di.REPORT_MARKER), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write('\n')

    print("\nMerge complete")
    print(f"- images: {sum(split_counts.values())} ({split_counts}); dropped duplicates: {report['dedup']['dropped_total']} "
          f"{report['dedup']['dropped_by_source']}")
    print(f"- labels: {report['labels']}")
    leak_text = ', '.join("%s: %d/%d" % (name, r['any'], r['n']) for name, r in leakage.items())
    print(f"- leakage (held-out vs train): {leak_text}")
    return {
        'total_images': sum(split_counts.values()),
        'total_annotations': sum(sum(h.values()) for h in class_hist.values()),
        'class_counts': {c: sum(class_hist[s][c] for s in SPLITS) for c in {c for s in SPLITS for c in class_hist[s]}},
        'splits': split_counts,
        'report': report,
    }


def process_yolo_dataset(input_dir, output_dir, split, current_classes, class_mapping, target_classes, allow_new_classes=False, include_empty=False, sample_size=0):
    """
    Procesa un split de un dataset YOLO aplicando remapeo de clases.
    
    Args:
        input_dir (str): Directorio con el dataset YOLO original
        output_dir (str): Directorio donde se guardará el dataset procesado
        split (str): Split a procesar (train, valid, test)
        current_classes (list): Lista de clases actuales en el dataset
        class_mapping (dict): Mapeo de clases (old_class -> new_class)
        target_classes (list): Lista de clases objetivo
        allow_new_classes (bool): Permitir clases nuevas no definidas en target_classes
        include_empty (bool): Incluir imágenes sin anotaciones
        sample_size (int): Número de imágenes a incluir (0 = todas)
    
    Returns:
        dict: Estadísticas del proceso
    """
    # Rutas de origen
    src_img_dir = os.path.join(input_dir, split, 'images')
    src_lbl_dir = os.path.join(input_dir, split, 'labels')
    
    # Verificar si existe este split
    if not os.path.exists(src_img_dir) or not os.path.isdir(src_img_dir):
        return None
    
    # Si no hay clase objetivo, usar las clases actuales
    if target_classes is None:
        target_classes = current_classes
        print(f"Usando clases actuales como clases objetivo: {target_classes}")
    
    # Si aún no tenemos clases objetivo y tenemos información de clases en el dataset, usarlas
    if target_classes is None and 'classes' in detect_dataset_structure(input_dir).get('structure', {}):
        target_classes = detect_dataset_structure(input_dir)['structure']['classes']
        print(f"Usando clases del dataset: {target_classes}")
    
    # Si aún no tenemos clases objetivo, usar una lista predeterminada
    if target_classes is None:
        target_classes = DEFAULT_TARGET_CLASSES
        print(f"Usando clases predeterminadas: {target_classes}")
    
    # Rutas de destino
    dst_img_dir = os.path.join(output_dir, split, 'images')
    dst_lbl_dir = os.path.join(output_dir, split, 'labels')
    
    # Crear directorios de destino
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_lbl_dir, exist_ok=True)
    
    # Estadísticas
    label_stats = new_label_stats()
    stats = {
        'total_images': 0,
        'total_annotations': 0,
        'class_counts': label_stats['class_counts'],
        'labels': label_stats,
    }
    
    # Procesar cada imagen
    for img_file in os.listdir(src_img_dir):
        if not (img_file.endswith('.jpg') or img_file.endswith('.jpeg') or img_file.endswith('.png')):
            continue
        
        img_path = os.path.join(src_img_dir, img_file)
        label_file = os.path.splitext(img_file)[0] + '.txt'
        label_path = os.path.join(src_lbl_dir, label_file)
        
        # Copiar imagen
        dst_img_path = os.path.join(dst_img_dir, img_file)
        shutil.copy2(img_path, dst_img_path)
        
        # Normalise labels: always 5-token boxes (polygons become their bounding box)
        dst_label_path = os.path.join(dst_lbl_dir, label_file)
        if os.path.exists(label_path):
            write_label_lines(dst_label_path, remap_label_lines(
                read_label_lines(label_path), current_classes, class_mapping or None, target_classes, label_stats))
        else:
            write_label_lines(dst_label_path, [])
        
        stats['total_images'] += 1
    
    return stats

def detect_dataset_structure(input_dir):
    """
    Detecta automáticamente el tipo y estructura del dataset.
    
    Args:
        input_dir (str): Directorio a analizar
        
    Returns:
        dict: Información sobre el tipo y estructura del dataset
    """
    info = {
        'type': 'unknown',  # 'coco', 'yolo', 'raw'
        'structure': {},
        'has_annotations': False
    }
    
    # Verificar si es estructura COCO
    ann_dir = os.path.join(input_dir, 'annotations')
    has_coco_annotations = False
    
    if os.path.exists(ann_dir) and os.path.isdir(ann_dir):
        annotation_files = [f for f in os.listdir(ann_dir) if f.endswith('.json')]
        if annotation_files:
            has_coco_annotations = True
            info['type'] = 'coco'
            info['structure']['annotations_dir'] = ann_dir
            info['has_annotations'] = True
            
            # Detectar subdirectorios de imágenes (train2017, val2017, etc.)
            img_dirs = {}
            possible_splits = []
            
            # Buscar patrones como "train2017", "val2020", etc.
            pattern = re.compile(r'(train|val|test|valid)(?:\d+|_v\d+)?')
            
            for item in os.listdir(input_dir):
                item_path = os.path.join(input_dir, item)
                if os.path.isdir(item_path) and pattern.match(item):
                    split = 'train' if item.startswith('train') else 'valid' if item.startswith('val') else 'test'
                    img_dirs[split] = item
                    possible_splits.append(item)
            
            if img_dirs:
                info['structure']['image_dirs'] = img_dirs
    
    # Verificar si es estructura YOLO
    if not has_coco_annotations:
        # Buscar estructura YOLO clásica (train/images, train/labels, etc.)
        train_images = os.path.join(input_dir, 'train', 'images')
        train_labels = os.path.join(input_dir, 'train', 'labels')
        
        valid_images = os.path.join(input_dir, 'valid', 'images')
        valid_labels = os.path.join(input_dir, 'valid', 'labels')
        
        if (os.path.exists(train_images) and os.path.isdir(train_images) and 
            os.path.exists(train_labels) and os.path.isdir(train_labels)):
            info['type'] = 'yolo'
            info['structure']['format'] = 'standard'  # train/images, train/labels
            info['has_annotations'] = True
            
            # Buscar data.yaml
            data_yaml_path = os.path.join(input_dir, 'data.yaml')
            if os.path.exists(data_yaml_path):
                info['structure']['data_yaml'] = data_yaml_path
                
                # Cargar clases de data.yaml
                try:
                    with open(data_yaml_path, 'r') as f:
                        data_yaml = yaml.safe_load(f)
                        if 'names' in data_yaml:
                            info['structure']['classes'] = data_yaml['names']
                except Exception as e:
                    print(f"Error al cargar data.yaml: {e}")
        
        # Revisar estructura invertida (images/train, labels/train)
        elif os.path.exists(os.path.join(input_dir, 'images')) and os.path.exists(os.path.join(input_dir, 'labels')):
            info['type'] = 'yolo'
            info['structure']['format'] = 'inverted'  # images/train, labels/train
            info['has_annotations'] = True
            
            # Buscar data.yaml
            data_yaml_path = os.path.join(input_dir, 'data.yaml')
            if os.path.exists(data_yaml_path):
                info['structure']['data_yaml'] = data_yaml_path
    
    # Si no es COCO ni YOLO, puede ser estructura RAW
    if info['type'] == 'unknown':
        # Verificar si hay imágenes y anotaciones en el directorio raíz
        image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        txt_files = [f for f in os.listdir(input_dir) if f.lower().endswith('.txt')]
        
        if image_files:
            info['type'] = 'raw'
            info['structure']['format'] = 'flat'  # imágenes y .txt en el directorio raíz
            
            # Verificar si hay archivos .txt con el mismo nombre que las imágenes
            image_bases = [os.path.splitext(img)[0] for img in image_files]
            txt_bases = [os.path.splitext(txt)[0] for txt in txt_files]
            
            common_bases = set(image_bases).intersection(set(txt_bases))
            if common_bases:
                info['has_annotations'] = True
    
    return info

def prepare_standard_structure(input_dir, output_dir, class_mapping, target_classes, sample_size=0, seed=0):
    """
    Prepara un dataset con estructura no estándar (raw) para convertirlo al formato YOLO estándar.
    
    Args:
        input_dir (str): Directorio de entrada
        output_dir (str): Directorio de salida
        class_mapping (dict): Mapeo de clases
        target_classes (list): Lista de clases objetivo
        sample_size (int): Número de imágenes a incluir por split (0 = todas)
        seed (int): Seed of the random split/shuffle (deterministic output)
        
    Returns:
        dict: Estadísticas del proceso
    """
    rng = random.Random(seed)
    print(f"\n=== Preparando dataset {input_dir} a estructura YOLO estándar ===")
    
    # Detectar la estructura del dataset
    structure_info = detect_dataset_structure(input_dir)
    
    if structure_info['type'] == 'unknown':
        print(f"⚠️ No se pudo determinar la estructura del dataset {input_dir}")
        return None
    
    print(f"Tipo de dataset detectado: {structure_info['type']}")
    
    if structure_info['type'] == 'yolo' and structure_info['structure'].get('format') == 'standard':
        print("El dataset ya tiene estructura YOLO estándar, solo se realizará remapeo de clases")
        return None
    
    # Crear directorios de salida
    os.makedirs(output_dir, exist_ok=True)
    
    for split in ['train', 'valid', 'test']:
        os.makedirs(os.path.join(output_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, 'labels'), exist_ok=True)
    
    total_images = 0
    label_stats = new_label_stats()
    class_counts = label_stats['class_counts']
    src_classes = structure_info.get('structure', {}).get('classes')
    resolved_mapping = class_mapping or None
    
    # Si no tenemos clases objetivo y tenemos información de clases en el dataset, usarlas
    if target_classes is None and 'classes' in structure_info.get('structure', {}):
        target_classes = structure_info['structure']['classes']
        print(f"Usando clases del dataset: {target_classes}")
    
    # Si aún no tenemos clases objetivo, usar una lista predeterminada
    if target_classes is None:
        target_classes = DEFAULT_TARGET_CLASSES
        print(f"Usando clases predeterminadas: {target_classes}")
    
    # Procesar según el tipo de dataset
    if structure_info['type'] == 'coco':
        # Ya existe una función para procesar COCO, solo con el nuevo mapeo
        # Esto se manejará con el llamado existente a convert_dataset
        return None
    
    elif structure_info['type'] == 'raw':
        # Procesar dataset con estructura plana
        print("Procesando dataset con estructura plana (imágenes y anotaciones en directorio raíz)")
        
        images_paths = []
        
        # Recopilar todos los pares imagen-etiqueta
        for file in os.listdir(input_dir):
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(input_dir, file)
                base_name = os.path.splitext(file)[0]
                label_file = f"{base_name}.txt"
                label_path = os.path.join(input_dir, label_file)
                
                if os.path.exists(label_path):
                    # Distribuir en train, valid, test según ratios 70/20/10
                    rand = rng.random()
                    if rand < 0.7:
                        split = 'train'
                    elif rand < 0.9:
                        split = 'valid'
                    else:
                        split = 'test'
                    images_paths.append((img_path, label_path, split))
        
        if not images_paths:
            print("⚠️ No se encontraron pares imagen-etiqueta válidos")
            return None
        
        # Mezclar aleatoriamente las imágenes
        rng.shuffle(images_paths)
        
        # Limitar número de imágenes si es necesario
        if sample_size > 0 and len(images_paths) > sample_size:
            images_paths = images_paths[:sample_size]
        
        # Procesar y copiar los archivos
        print("Copiando archivos...")
        for img_path, label_path, split in tqdm(images_paths, desc=f"Procesando", unit="archivos"):
            img_file = os.path.basename(img_path)
            label_file = os.path.basename(label_path)
            
            # Destinos
            img_dest = os.path.join(output_dir, split, 'images', img_file)
            label_dest = os.path.join(output_dir, split, 'labels', label_file)
            
            # Copiar imagen
            shutil.copy2(img_path, img_dest)
            
            # Normalise labels: always 5-token boxes (polygons become their bounding box)
            write_label_lines(label_dest, remap_label_lines(
                read_label_lines(label_path), src_classes, resolved_mapping, target_classes, label_stats))
            
            total_images += 1
    
    elif structure_info['type'] == 'yolo' and structure_info['structure'].get('format') == 'inverted':
        # Procesar dataset YOLO con estructura invertida (images/train, labels/train)
        print("Procesando dataset YOLO con estructura invertida (images/train, labels/train)")
        
        images_dir = os.path.join(input_dir, 'images')
        labels_dir = os.path.join(input_dir, 'labels')
        
        # Revisar todos los directorios de split disponibles
        available_splits = []
        for possible_split in ['train', 'valid', 'val', 'test']:
            split_images = os.path.join(images_dir, possible_split)
            if os.path.exists(split_images) and os.path.isdir(split_images):
                if possible_split == 'val':
                    # Estandarizar 'val' como 'valid'
                    available_splits.append('valid')
                else:
                    available_splits.append(possible_split)
        
        # Si no se encuentran splits explícitos, tratar como si todo fuera 'train'
        if not available_splits:
            available_splits = ['train']
            if os.path.exists(images_dir) and os.path.isdir(images_dir):
                # Asumimos que las imágenes están directamente en el directorio 'images'
                split_to_dir = {'train': images_dir}  
            else:
                print(f"⚠️ No se encontraron directorios de imágenes válidos")
                return None
        else:
            # Mapear cada split a su directorio correspondiente
            split_to_dir = {}
            for split in available_splits:
                split_name = 'val' if split == 'valid' else split
                split_to_dir[split] = os.path.join(images_dir, split_name)
        
        print(f"Splits encontrados: {available_splits}")
        
        # Verificar redistribución de splits
        do_auto_split = False
        if len(available_splits) == 1 and available_splits[0] == 'train':
            # Verificar cuántas imágenes hay en train
            train_images_dir = split_to_dir['train']
            all_images = [f for f in os.listdir(train_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            if len(all_images) > 100:  # Solo redistribuir si hay suficientes imágenes
                print("Todas las imágenes están en 'train'. Redistribuyendo automáticamente en train/valid/test (70%/20%/10%)")
                do_auto_split = True
                
                # Obtener todas las imágenes y labels
                image_label_pairs = []
                for img_file in all_images:
                    img_path = os.path.join(train_images_dir, img_file)
                    base_name = os.path.splitext(img_file)[0]
                    label_file = f"{base_name}.txt"
                    label_path = os.path.join(labels_dir, 'train', label_file)
                    
                    if os.path.exists(label_path):
                        image_label_pairs.append((img_path, label_path))
                
                # Mezclar aleatoriamente
                rng.shuffle(image_label_pairs)
                
                # Dividir según proporciones
                total = len(image_label_pairs)
                train_count = int(total * 0.7)
                valid_count = int(total * 0.2)
                
                train_pairs = image_label_pairs[:train_count]
                valid_pairs = image_label_pairs[train_count:train_count+valid_count]
                test_pairs = image_label_pairs[train_count+valid_count:]
                
                # Crear diccionario de pares por split
                split_pairs = {
                    'train': train_pairs,
                    'valid': valid_pairs,
                    'test': test_pairs
                }
                
                # Procesar cada split con la distribución automática
                for split, pairs in split_pairs.items():
                    print(f"Procesando split: {split} ({len(pairs)} imágenes)")
                    
                    for img_path, label_path in tqdm(pairs, desc=f"Copiando {split}"):
                        img_file = os.path.basename(img_path)
                        label_file = os.path.basename(label_path)
                        
                        img_dest = os.path.join(output_dir, split, 'images', img_file)
                        label_dest = os.path.join(output_dir, split, 'labels', label_file)
                        
                        # Copiar imagen
                        shutil.copy2(img_path, img_dest)
                        
                        # Normalise labels: always 5-token boxes (polygons become their bounding box)
                        if os.path.exists(label_path):
                            write_label_lines(label_dest, remap_label_lines(
                                read_label_lines(label_path), src_classes, resolved_mapping, target_classes, label_stats))
                        else:
                            write_label_lines(label_dest, [])
                        
                        total_images += 1
        
        # Si no hacemos redistribución automática, procesar normalmente cada split encontrado
        if not do_auto_split:
            # Procesar cada split
            for split in available_splits:
                split_images_dir = split_to_dir[split]
                split_name = 'val' if split == 'valid' else split
                split_labels_dir = os.path.join(labels_dir, split_name)
                
                if not os.path.exists(split_labels_dir):
                    # Intentar inferir el directorio de etiquetas si no existe exactamente con ese nombre
                    candidates = [
                        os.path.join(labels_dir, split_name),
                        os.path.join(labels_dir, 'train' if split_name == 'val' else 'val' if split_name == 'train' else split_name),
                        labels_dir  # Como último recurso, usar el directorio principal
                    ]
                    
                    for candidate in candidates:
                        if os.path.exists(candidate) and os.path.isdir(candidate):
                            split_labels_dir = candidate
                            break
                
                print(f"Procesando split: {split}")
                print(f"  Directorio de imágenes: {split_images_dir}")
                print(f"  Directorio de etiquetas: {split_labels_dir}")
                
                # Obtener todas las imágenes
                img_files = [f for f in os.listdir(split_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                # Limitar si es necesario
                if sample_size > 0 and len(img_files) > sample_size:
                    img_files = rng.sample(img_files, sample_size)
                
                print(f"  Procesando {len(img_files)} imágenes")
                
                for img_file in tqdm(img_files, desc=f"Procesando {split}", unit="img"):
                    img_path = os.path.join(split_images_dir, img_file)
                    base_name = os.path.splitext(img_file)[0]
                    label_file = f"{base_name}.txt"
                    label_path = os.path.join(split_labels_dir, label_file)
                    
                    img_dest = os.path.join(output_dir, split, 'images', img_file)
                    label_dest = os.path.join(output_dir, split, 'labels', label_file)
                    
                    # Copiar imagen
                    shutil.copy2(img_path, img_dest)
                    
                    # Normalise labels: always 5-token boxes (polygons become their bounding box)
                    if os.path.exists(label_path):
                        write_label_lines(label_dest, remap_label_lines(
                            read_label_lines(label_path), src_classes, resolved_mapping, target_classes, label_stats))
                    else:
                        write_label_lines(label_dest, [])
                    
                    total_images += 1
    
    # Crear archivo data.yaml
    yaml_content = {
        'train': './train/images',
        'val': './valid/images',
        'test': './test/images',
        'nc': len(target_classes),
        'names': target_classes
    }
    
    with open(os.path.join(output_dir, 'data.yaml'), 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
    
    print(f"\nEstructura de datos preparada en: {output_dir}")
    print(f"Total de imágenes: {total_images}")
    print("Conteo de clases:")
    for cls, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"- {cls}: {count}")
    
    return {'total_images': total_images, 'class_counts': class_counts, 'labels': label_stats}

def main(argv=None):
    parser = argparse.ArgumentParser(description="Dataset Processor Tool - Conversión y procesamiento avanzado de datasets")
    
    # Argumentos básicos
    parser.add_argument('--input-dir', type=str, help='Directorio de entrada con el dataset original')
    parser.add_argument('--output-dir', type=str, required=True, help='Directorio de salida para guardar el dataset procesado')
    parser.add_argument('--config', type=str, default=DEFAULT_CONFIG_PATH, help='Archivo de configuración YAML con el mapeo de clases')
    parser.add_argument('--decision', action='append', default=[], metavar='NAME=CHOICE',
                        help='Override a taxonomy decision of the config (repeatable), e.g. --decision scratch=drop')
    parser.add_argument('--allow-unmapped', action='store_true',
                        help='Drop source classes that the mapping does not list instead of failing')
    
    # Opciones de procesamiento
    parser.add_argument('--input-format', type=str, choices=['auto', 'coco', 'yolo', 'raw'], default='auto', help='Formato del dataset de entrada')
    parser.add_argument('--use-remapping', action='store_true', help='Aplicar remapeo de clases según el archivo de configuración')
    parser.add_argument('--allow-new-classes', action='store_true', help='Permitir clases nuevas no definidas en las clases objetivo')
    parser.add_argument('--include-empty', action='store_true', help='Incluir imágenes sin anotaciones')
    parser.add_argument('--sample-size', type=int, default=0, help='Número de imágenes a incluir por split (0=todas)')
    
    # Opciones para fusión de datasets (nueva funcionalidad)
    parser.add_argument('--merge-datasets', action='store_true', help='Fusionar múltiples datasets en uno solo')
    parser.add_argument('--input-dirs', nargs='+', help='Lista de directorios con datasets a combinar (para fusión)')
    parser.add_argument('--train-ratio', type=float, default=0.7, help='Proporción de imágenes para entrenamiento (para fusión)')
    parser.add_argument('--val-ratio', type=float, default=0.2, help='Proporción de imágenes para validación (para fusión)')
    parser.add_argument('--test-ratio', type=float, default=0.1, help='Proporción de imágenes para prueba (para fusión)')
    
    # Merge integrity options (feed RAW sources; the mapping is applied here)
    parser.add_argument('--seed', type=int, default=0, help='Seed of every random choice (deterministic output)')
    parser.add_argument('--split-mode', choices=['resplit', 'preserve'], default='resplit',
                        help="resplit: regroup and re-split by photo group; preserve: keep the source splits, train wins")
    parser.add_argument('--phash-threshold', type=int, default=4, help='Max perceptual-hash Hamming distance (of 64) to link two images')
    parser.add_argument('--ncc-min', type=float, default=0.95, help='Min thumbnail correlation to call a link near-identical')
    parser.add_argument('--no-mirror', action='store_true', help='Do not link horizontally mirrored copies')
    parser.add_argument('--no-stem-links', action='store_true', help='Do not link images that share a Roboflow stem')
    parser.add_argument('--no-stem-dedup', action='store_true', help='Group, but do not drop, cross-source copies that share a stem')
    parser.add_argument('--family', action='append', default=[], metavar='[SOURCE:]NAME=REGEX',
                        help='Files whose name matches REGEX are ONE group (fixed camera, template family, video). '
                             'A (?P<family>...) group in REGEX gives one group per value. Repeatable')
    parser.add_argument('--single-group-source', action='append', default=[], metavar='TAG',
                        help='Treat the whole source TAG as one group (a fixed camera): its images never straddle splits')
    parser.add_argument('--max-group-size', type=int, default=500,
                        help='Groups larger than this are never split: with resplit they go whole to train')
    parser.add_argument('--no-orb-link', action='store_true',
                        help='Skip the ORB keypoint links that group crops / watermarked / recoloured copies (faster, leakier)')
    parser.add_argument('--source-names', nargs='+', help='One short tag per --input-dirs entry (default: directory names)')
    parser.add_argument('--source-priority', nargs='+', help='Source tags, first wins when the same photo appears in several')
    parser.add_argument('--drop-emptied', action='store_true',
                        help='Drop images whose boxes were all removed by the mapping (default: keep them as background)')
    parser.add_argument('--damage-drop', choices=['image', 'background'], default='image',
                        help="Images that contained a damage class dropped by a decision (e.g. crack): "
                             "'image' (default) drops the image; 'background' keeps it with no box")
    parser.add_argument('--include-unlabeled', action='store_true', help='Keep images without a label file as background')
    parser.add_argument('--overwrite', action='store_true', help='Replace the generated files of a previous run in --output-dir')
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1),
                        help='Processes used to fingerprint images (0 = serial)')
    
    args = parser.parse_args(argv)
    
    # Load the class mapping (errors out on a missing/invalid config or an invalid --decision)
    try:
        class_mapping, target_classes = load_mapping_config(args.config, parse_decisions(args.decision))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    
    if args.use_remapping:
        print(f"Mapeo de clases cargado desde: {args.config}")
        print(f"Clases objetivo: {target_classes}")
    
    # Procesar según el modo seleccionado
    if args.merge_datasets:
        # Modo de fusión de datasets
        if not args.input_dirs or len(args.input_dirs) < 2:
            parser.error("to merge datasets give --input-dirs with at least two directories")
        total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
        if abs(total_ratio - 1.0) > 0.001:
            parser.error(f"split ratios must add up to 1.0, got {total_ratio}")
        for input_dir in args.input_dirs:
            if not os.path.isdir(input_dir):
                parser.error(f"input directory does not exist: {input_dir}")

        print(f"Merging {len(args.input_dirs)} datasets...")
        integrity = di.IntegrityConfig(
            phash_threshold=args.phash_threshold,
            ncc_min=args.ncc_min,
            mirror_aware=not args.no_mirror,
            link_stems=not args.no_stem_links,
            stem_dedup=not args.no_stem_dedup,
            orb_link=not args.no_orb_link,
            seed=args.seed,
            split_mode=args.split_mode,
            source_priority=args.source_priority,
        )
        decisions = parse_decisions(args.decision)
        try:
            family_rules = tuple([di.parse_family_rule(t) for t in args.family]
                                 + [di.parse_family_rule('source=.*', whole_source=tag) for tag in args.single_group_source])
        except ValueError as exc:
            parser.error(str(exc))
        integrity.family_rules = family_rules
        integrity.max_group_size = args.max_group_size
        try:
            drop_image_classes = damage_dropped_sources(args.config, decisions) if args.damage_drop == 'image' else []
            merge_datasets(
                args.input_dirs,
                args.output_dir,
                class_mapping,
                target_classes,
                {'train': args.train_ratio, 'valid': args.val_ratio, 'test': args.test_ratio},
                args.use_remapping,
                source_names=args.source_names,
                integrity=integrity,
                keep_emptied=not args.drop_emptied,
                include_unlabeled=args.include_unlabeled,
                overwrite=args.overwrite,
                workers=args.workers,
                allow_unmapped=args.allow_unmapped,
                report_extras={'config': os.path.abspath(args.config), 'decisions': decisions,
                               'damage_drop': args.damage_drop},
                drop_image_classes=drop_image_classes,
            )
        except ValueError as exc:
            parser.error(str(exc))

        print(f"\nDataset de salida: {args.output_dir}")
        print(f"Archivo de configuración: {args.output_dir}/data.yaml")
    else:
        # Modo de procesamiento de dataset individual
        if not args.input_dir:
            print("Error: Para procesar un dataset individual, debe especificar --input-dir.")
            return
        
        if not os.path.exists(args.input_dir):
            print(f"Error: El directorio {args.input_dir} no existe.")
            return
        
        # Detectar automáticamente el formato del dataset si es 'auto'
        if args.input_format == 'auto':
            structure_info = detect_dataset_structure(args.input_dir)
            format_type = structure_info['type']
            print(f"Formato de dataset detectado: {format_type}")
        else:
            format_type = args.input_format
            structure_info = {'type': format_type}
        
        # Procesar según el formato
        if format_type == 'coco':
            # Convertir de COCO a YOLO con remapeo integrado
            stats = convert_coco_to_yolo(
                args.input_dir, 
                args.output_dir, 
                class_mapping if args.use_remapping else None,
                target_classes if args.use_remapping else None,
                args.sample_size
            )
            
        elif format_type == 'raw':
            # Preparar dataset con estructura no estándar
            stats = prepare_standard_structure(
                args.input_dir,
                args.output_dir,
                structure_info,
                class_mapping if args.use_remapping else None,
                target_classes if args.use_remapping else None,
                args.include_empty,
                args.sample_size
            )
            
        elif format_type == 'yolo':
            # Procesar dataset YOLO (con posibilidad de remapear clases)
            stats = process_yolo_dataset(
                args.input_dir,
                args.output_dir,
                class_mapping if args.use_remapping else None,
                target_classes if args.use_remapping else None,
                args.include_empty,
                args.sample_size
            )
        else:
            print(f"Error: Formato de dataset no soportado: {format_type}")
            return
        
        print(f"\n✅ Dataset procesado correctamente!")
        print(f"Dataset de salida: {args.output_dir}")
        print(f"Archivo de configuración: {args.output_dir}/data.yaml")

if __name__ == "__main__":
    main()
