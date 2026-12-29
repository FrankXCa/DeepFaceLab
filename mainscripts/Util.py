import pickle
import os
import tempfile
from pathlib import Path

import cv2

from DFLIMG import *
from facelib import LandmarksProcessor, FaceType
from core.interact import interact as io
from core import pathex
from core.cv2ex import *


def process_faceset_folder(dirpath, suffix, processor, **options):
    """Resize or enhance a faceset, then optionally replace the originals."""
    paths = []
    for filename in pathex.get_image_paths(dirpath):
        path = Path(filename)
        if path.name.lower().endswith('_debug.jpg'):
            face = DFLIMG.load(path)
            if face is not None and not face.has_data():
                continue
        paths.append(path)
    output = dirpath.with_name(dirpath.name + suffix)
    worker = processor(paths, output, **options)
    count = len(paths)
    if not count:
        io.log_err(f"No images in {dirpath}.")
        return 1
    output.mkdir(exist_ok=True)
    if any((output / path.name).exists() for path in paths):
        if not io.input_bool(f"Replace matching images in {output}?", False):
            return

    io.log_info(f"Processing to {output}")
    result = worker.run()
    if len(result) != count:
        io.log_err(f"Processed {len(result)} of {count} images. Kept results in {output} and originals unchanged.")
        return 1
    if not io.input_bool(f"Merge {output} to {dirpath}?", True):
        return

    for original, processed in result:
        try:
            processed.replace(original)
        except OSError as exc:
            io.log_err(f"Cannot replace {original}. {exc}. Remaining results are in {output}.")
            return 1
    if not any(output.iterdir()):
        output.rmdir()


def save_faceset_metadata_folder(input_path):
    input_path = Path(input_path)

    metadata_filepath = input_path / 'meta.dat'

    io.log_info (f"Saving metadata to {str(metadata_filepath)}\r\n")

    d = {}
    for filepath in io.progress_bar_generator( pathex.get_image_paths(input_path), "Processing"):
        filepath = Path(filepath)
        dflimg = DFLIMG.load (filepath)
        if dflimg is None or not dflimg.has_data():
            io.log_info(f"{filepath} is not a dfl image file")
            continue
            
        dfl_dict = dflimg.get_dict()
        d[filepath.name] = ( dflimg.get_shape(), dfl_dict )

    if not d:
        io.log_err("No face metadata to save.")
        return 1
    metadata_filepath.write_bytes(pickle.dumps(d))

    io.log_info("Now you can edit images.")
    io.log_info("!!! Keep same filenames in the folder.")
    io.log_info("You can change size of images, restoring process will downscale back to original size.")
    io.log_info("After that, use restore metadata.")

def restore_faceset_metadata_folder(input_path):
    input_path = Path(input_path)

    metadata_filepath = input_path / 'meta.dat'
    io.log_info (f"Restoring metadata from {str(metadata_filepath)}.\r\n")

    try:
        d = pickle.loads(metadata_filepath.read_bytes())
    except (OSError, pickle.UnpicklingError, EOFError, ValueError) as exc:
        io.log_err(f"Cannot read {metadata_filepath}. {exc}")
        return 1
    if not isinstance(d, dict) or not d:
        io.log_err(f"No face metadata in {metadata_filepath}.")
        return 1

    for filepath in io.progress_bar_generator( pathex.get_image_paths(input_path, image_extensions=['.jpg'], return_Path_class=True), "Processing"):
        saved_data = d.get(filepath.name, None)
        if saved_data is None:
            io.log_info(f"No saved metadata for {filepath}")
            continue
        
        shape, dfl_dict = saved_data

        img = cv2_imread (filepath)
        if img is None:
            io.log_err(f"Cannot read {filepath}.")
            continue
        if img.shape != shape:
            img = cv2.resize (img, (shape[1], shape[0]), interpolation=cv2.INTER_LANCZOS4 )

            cv2_imwrite (str(filepath), img, [int(cv2.IMWRITE_JPEG_QUALITY), 100] )

        dflimg = DFLJPG.load(filepath)
        if dflimg is None:
            io.log_err(f"Cannot load JPEG metadata for {filepath}.")
            continue
        dflimg.set_dict(dfl_dict)
        dflimg.save()
        del d[filepath.name]

    if d:
        io.log_err(f"Could not restore {len(d)} saved entries. Kept {metadata_filepath} for retry.")
        return 1
    metadata_filepath.unlink()

def add_landmarks_debug_images(input_path):
    io.log_info ("Adding landmarks debug images...")

    for filepath in io.progress_bar_generator( pathex.get_image_paths(input_path), "Processing"):
        filepath = Path(filepath)

        img = cv2_imread(str(filepath))

        dflimg = DFLIMG.load (filepath)

        if dflimg is None or not dflimg.has_data():
            io.log_err (f"{filepath.name} is not a dfl image file")
            continue
        
        if img is not None:
            face_landmarks = dflimg.get_landmarks()
            face_type = FaceType.fromString ( dflimg.get_face_type() )
            
            if face_type == FaceType.MARK_ONLY:
                rect = dflimg.get_source_rect()
                LandmarksProcessor.draw_rect_landmarks(img, rect, face_landmarks, FaceType.FULL )
            else:
                LandmarksProcessor.draw_landmarks(img, face_landmarks, transparent_mask=True )
            
            
            
            output_file = filepath.with_name(filepath.stem + '_debug.jpg')
            if output_file.exists():
                existing = DFLIMG.load(output_file)
                if existing is None or existing.has_data():
                    io.log_err(f"Skipping preview to keep existing file {output_file.name}.")
                    continue
            cv2_imwrite(output_file, img, [int(cv2.IMWRITE_JPEG_QUALITY), 50] )

def rename_faces(input_path, renames, trash=()):
    """Rename selected faces and keep rejected images in a separate folder."""
    input_path = Path(input_path)
    renames = [(src, dst) for src, dst in renames if src.name != dst.name]
    moves = []

    def move(src, dst):
        if os.path.lexists(dst):
            raise FileExistsError(dst)
        src.rename(dst)
        moves.append((src, dst))

    # Keep intermediate names away from real images, including names ending in _tmp.
    stage = Path(tempfile.mkdtemp(prefix='.sort-', dir=input_path)) if renames else None
    try:
        if trash:
            trash_path = input_path.parent / (input_path.name + '_trash')
            trash_path.mkdir(exist_ok=True)
            if trash_path.samefile(input_path):
                raise ValueError("The trash directory must differ from the input directory.")
            io.log_info(f"Moving {len(trash)} items to {trash_path}")
            for src in io.progress_bar_generator(trash, "Moving trash", leave=False):
                dst = trash_path / src.name
                suffix = 0
                while os.path.lexists(dst):
                    suffix += 1
                    dst = trash_path / f'{src.stem}.{suffix}{src.suffix}'
                move(src, dst)

        for src, dst in io.progress_bar_generator(renames, "Renaming", leave=False):
            move(src, stage / dst.name)
        for _, dst in io.progress_bar_generator(renames, "Renaming"):
            move(stage / dst.name, dst)
    except BaseException:
        for old, new in reversed(moves):
            if not os.path.lexists(old):
                new.rename(old)
        raise
    finally:
        if stage is not None and not any(stage.iterdir()):
            stage.rmdir()


def recover_original_aligned_filename(input_path):
    io.log_info("Recovering original aligned filename...")

    def face_order(path):
        frame, sep, index = path.stem.rpartition('_')
        # Keep frame_10 after frame_9 on a repeated restore.
        return (frame, int(index)) if sep and index.isdecimal() else (path.stem, -1)

    counts = {}
    renames = []
    paths = pathex.get_image_paths(input_path, return_Path_class=True)
    paths.sort(key=face_order)
    for path in io.progress_bar_generator(paths, "Processing"):
        face = DFLIMG.load(path)
        source = face.get_source_filename() if face is not None and face.has_data() else None
        if not source:
            io.log_err(f"No source filename for {path.name}.")
            continue
        stem = Path(source).stem
        key = os.path.normcase(stem)
        index = counts.get(key, 0)
        counts[key] = index + 1
        renames.append((path, path.with_name(f'{stem}_{index}{path.suffix}')))

    if not renames:
        io.log_err("No original face filenames to recover.")
        return 1
    rename_faces(input_path, renames)

def export_faceset_mask(input_dir):
    for filename in io.progress_bar_generator(pathex.get_image_paths (input_dir), "Processing"):
        filepath = Path(filename)
        
        if '_mask' in filepath.stem:
            continue
        
        mask_filepath = filepath.parent / (filepath.stem+'_mask'+filepath.suffix)
        
        dflimg = DFLJPG.load(filepath)
        
        H,W,C = dflimg.shape
        
        seg_ie_polys = dflimg.get_seg_ie_polys()
        
        if dflimg.has_xseg_mask():
            mask = dflimg.get_xseg_mask()
            mask[mask < 0.5] = 0.0
            mask[mask >= 0.5] = 1.0
        elif seg_ie_polys.has_polys():
            mask = np.zeros ((H,W,1), dtype=np.float32)
            seg_ie_polys.overlay_mask(mask)
        else:
            raise Exception(f'no mask in file {filepath}')
        
        
        cv2_imwrite(mask_filepath, (mask*255).astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), 100] )
