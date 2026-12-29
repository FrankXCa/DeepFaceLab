import pickle
import struct
import tempfile
from pathlib import Path

import samplelib.SampleLoader
from core.interact import interact as io
from samplelib import Sample
from core import pathex

packed_faceset_filename = 'faceset.pak'

class PackedFaceset():
    VERSION = 1

    @staticmethod
    def pack(samples_path):
        samples_dat_path = samples_path / packed_faceset_filename
        if samples_dat_path.exists() and not io.input_bool(f"Replace {samples_dat_path}?", False):
            return

        dir_names = pathex.get_all_dir_names(samples_path)
        as_person_faceset = bool(dir_names) and io.input_bool(
            f"{len(dir_names)} subdirectories found, process as person faceset?", True)
        if as_person_faceset:
            image_paths = [p for name in dir_names for p in pathex.get_image_paths(samples_path / name)]
        else:
            image_paths = pathex.get_image_paths(samples_path)

        samples = samplelib.SampleLoader.load_face_samples(image_paths)
        if not samples:
            io.log_err("No valid faces to pack.")
            return 1

        # The loader skips images without face metadata. Only packed files may be removed.
        sources = []
        configs = []
        for sample in io.progress_bar_generator(samples, "Processing"):
            source = Path(sample.filename)
            sources.append(source)
            sample.filename = source.name
            if as_person_faceset:
                sample.person_name = source.parent.name
            configs.append(sample.get_config())

        with tempfile.TemporaryDirectory(dir=samples_path) as tmp:
            staged = Path(tmp) / packed_faceset_filename
            with staged.open("wb") as out:
                metadata = pickle.dumps(configs, 4)
                out.write(struct.pack("QQ", PackedFaceset.VERSION, len(metadata)))
                out.write(metadata)
                del metadata, configs
                table = out.tell()
                out.write(bytes(8 * (len(sources) + 1)))
                start = out.tell()
                offsets = [0]
                for source in io.progress_bar_generator(sources, "Packing"):
                    out.write(source.read_bytes())
                    offsets.append(out.tell() - start)
                out.seek(table)
                for offset in offsets:
                    out.write(struct.pack("Q", offset))
            staged.replace(samples_dat_path)

        if io.input_bool(f"Delete the {len(sources)} original files stored in faceset.pak?", False):
            for source in io.progress_bar_generator(sources, "Deleting files"):
                source.unlink()
            if as_person_faceset:
                for folder in {source.parent for source in sources}:
                    if not any(folder.iterdir()):
                        folder.rmdir()

    @staticmethod
    def unpack(samples_path):
        samples_dat_path = samples_path / packed_faceset_filename
        if not samples_dat_path.exists():
            io.log_err(f"{samples_dat_path} : file not found.")
            return 1

        if not io.input_bool("Unpack faceset.pak, overwrite matching files and remove faceset.pak?", False):
            return

        samples = PackedFaceset.load(samples_path, verify_offsets=True)
        if not samples:
            io.log_err("No faces to unpack.")
            return 1

        for sample in io.progress_bar_generator(samples, "Unpacking"):
            person_name = sample.person_name
            if person_name is not None:
                person_path = samples_path / person_name
                person_path.mkdir(parents=True, exist_ok=True)

                target_filepath = person_path / sample.filename
            else:
                target_filepath = samples_path / sample.filename

            target_filepath.write_bytes(sample.read_raw_file())

        samples_dat_path.unlink()

    @staticmethod
    def path_contains(samples_path):
        samples_dat_path = samples_path / packed_faceset_filename
        return samples_dat_path.exists()
    
    @staticmethod
    def load(samples_path, *, verify_offsets=False):
        samples_dat_path = samples_path / packed_faceset_filename
        if not samples_dat_path.exists():
            return None

        f = open(samples_dat_path, "rb")
        version, = struct.unpack("Q", f.read(8) )
        if version != PackedFaceset.VERSION:
            raise NotImplementedError

        sizeof_samples_bytes, = struct.unpack("Q", f.read(8) )

        samples_configs = pickle.loads ( f.read(sizeof_samples_bytes) )
        samples = []
        for sample_config in samples_configs:
            sample_config = pickle.loads(pickle.dumps (sample_config))
            samples.append ( Sample (**sample_config) )

        offsets = [ struct.unpack("Q", f.read(8) )[0] for _ in range(len(samples)+1) ]
        data_start_offset = f.tell()
        f.close()

        if verify_offsets:
            # Legacy v1 writers used an absolute terminal offset.
            size = samples_dat_path.stat().st_size
            if offsets[-1] == size:
                # A truncated relative-offset file can look like a legacy one.
                if samples and Path(samples[-1].filename).suffix.lower() in (".jpg", ".jpeg"):
                    with samples_dat_path.open("rb") as packed:
                        packed.seek(-2, 2)
                        if packed.read(2) != b"\xff\xd9":
                            raise ValueError("Incomplete or invalid faceset.pak. No files were unpacked.")
                offsets[-1] -= data_start_offset
            if (offsets[0] != 0 or offsets[-1] != size - data_start_offset
                    or any(end <= start for start, end in zip(offsets, offsets[1:]))):
                raise ValueError("Incomplete or invalid faceset.pak. No files were unpacked.")

        for i, sample in enumerate(samples):
            start_offset, end_offset = offsets[i], offsets[i+1]
            sample.set_filename_offset_size( str(samples_dat_path), data_start_offset+start_offset, end_offset-start_offset )

        return samples
