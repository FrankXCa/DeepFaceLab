import contextlib
import ctypes
from ctypes import wintypes
import hashlib
import json
import multiprocessing
import os
import pickle
import stat
import sys
import time
import traceback
import unicodedata
import uuid
from pathlib import Path

import cv2
import msvcrt
import numpy as np

from core import imagelib, pathex
from core.cv2ex import *
from core.interact import interact as io
from core.joblib import Subprocessor
from merger import MergeFaceAvatar, MergeMasked, MergerConfig

from .MergerScreen import Screen, ScreenManager


_MERGER_TXN_PREFIX = ".__dfl_merger_txn__"
_MERGER_ARTIFACT_PREFIX = ".__dfl_merger_artifact__"
_MERGER_INTERNAL_PREFIX = ".__dfl_merger_"
_MERGER_OWNERSHIP_FILENAME = ".__dfl_merger_ownership__.lock"
_MERGER_TXN_WRITE_VERSION = 3
_MERGER_TXN_RECOVERY_VERSIONS = (2, 3)
_MERGER_PAIR_IDENTITY_VERSION = 2
_MERGER_LOCK_TIMEOUT = 5.0
_MERGER_LOCK_RETRY_INTERVAL = 0.025
_MERGER_WORKER_SHUTDOWN_TIMEOUT = 5.0
_RUN_LOCK_OFFSET = 0
_OPERATION_LOCK_OFFSET = 1
_LOCK_METADATA_OFFSET = 2
_QUARANTINED_OUTPUT_OWNERSHIPS = []


class _OutputPublicationError(RuntimeError):
    pass


class _OutputOwnershipError(RuntimeError):
    pass


_GENERIC_READ = 0x80000000
_FILE_SHARE_READ = 0x00000001
_OPEN_EXISTING = 3
_FILE_ATTRIBUTE_REPARSE_POINT = 0x00000400
_FILE_ATTRIBUTE_DIRECTORY = 0x00000010
_FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
_FILE_TYPE_DISK = 0x0001
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
_VOLUME_NAME_DOS = 0x0
_FILE_NAME_NORMALIZED = 0x0


class _ByHandleFileInformation(ctypes.Structure):
    _fields_ = [
        ('dwFileAttributes', wintypes.DWORD),
        ('ftCreationTime', wintypes.FILETIME),
        ('ftLastAccessTime', wintypes.FILETIME),
        ('ftLastWriteTime', wintypes.FILETIME),
        ('dwVolumeSerialNumber', wintypes.DWORD),
        ('nFileSizeHigh', wintypes.DWORD),
        ('nFileSizeLow', wintypes.DWORD),
        ('nNumberOfLinks', wintypes.DWORD),
        ('nFileIndexHigh', wintypes.DWORD),
        ('nFileIndexLow', wintypes.DWORD),
    ]


_KERNEL32 = ctypes.WinDLL('kernel32', use_last_error=True)
_CREATE_FILE_W = _KERNEL32.CreateFileW
_CREATE_FILE_W.argtypes = (
    wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
_CREATE_FILE_W.restype = wintypes.HANDLE
_GET_FILE_INFORMATION_BY_HANDLE = _KERNEL32.GetFileInformationByHandle
_GET_FILE_INFORMATION_BY_HANDLE.argtypes = (
    wintypes.HANDLE, ctypes.POINTER(_ByHandleFileInformation))
_GET_FILE_INFORMATION_BY_HANDLE.restype = wintypes.BOOL
_GET_FINAL_PATH_NAME_BY_HANDLE_W = _KERNEL32.GetFinalPathNameByHandleW
_GET_FINAL_PATH_NAME_BY_HANDLE_W.argtypes = (
    wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD)
_GET_FINAL_PATH_NAME_BY_HANDLE_W.restype = wintypes.DWORD
_GET_FILE_TYPE = _KERNEL32.GetFileType
_GET_FILE_TYPE.argtypes = (wintypes.HANDLE,)
_GET_FILE_TYPE.restype = wintypes.DWORD
_GET_CURRENT_PROCESS = _KERNEL32.GetCurrentProcess
_GET_CURRENT_PROCESS.argtypes = ()
_GET_CURRENT_PROCESS.restype = wintypes.HANDLE
_GET_PROCESS_ID = _KERNEL32.GetProcessId
_GET_PROCESS_ID.argtypes = (wintypes.HANDLE,)
_GET_PROCESS_ID.restype = wintypes.DWORD
_GET_PROCESS_TIMES = _KERNEL32.GetProcessTimes
_GET_PROCESS_TIMES.argtypes = (
    wintypes.HANDLE, ctypes.POINTER(wintypes.FILETIME),
    ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME),
    ctypes.POINTER(wintypes.FILETIME))
_GET_PROCESS_TIMES.restype = wintypes.BOOL
_CLOSE_HANDLE = _KERNEL32.CloseHandle
_CLOSE_HANDLE.argtypes = (wintypes.HANDLE,)
_CLOSE_HANDLE.restype = wintypes.BOOL


def _current_process_identity():
    process = _GET_CURRENT_PROCESS()
    publisher_pid = int(_GET_PROCESS_ID(process))
    if not 1 <= publisher_pid <= 0xffffffff:
        raise _OutputPublicationError(
            'Unable to obtain the Merger publisher process identifier.')

    times = [wintypes.FILETIME() for _ in range(4)]
    if not _GET_PROCESS_TIMES(
            process, *(ctypes.byref(value) for value in times)):
        error = ctypes.get_last_error()
        raise _OutputPublicationError(
            f'Unable to obtain the Merger publisher creation time: '
            f'Windows error {error}.')
    creation = times[0]
    publisher_creation_ticks = (
        (int(creation.dwHighDateTime) << 32) |
        int(creation.dwLowDateTime))
    if not 1 <= publisher_creation_ticks <= 0xffffffffffffffff:
        raise _OutputPublicationError(
            'Invalid Merger publisher process creation time.')
    return publisher_pid, publisher_creation_ticks


def _filesystem_identity(stat_result):
    identity = (int(stat_result.st_dev), int(stat_result.st_ino))
    if identity == (0, 0):
        raise _OutputOwnershipError(
            'The output filesystem does not expose a stable directory identity.')
    return identity


def _reject_reparse_point(path, stat_result, label):
    attributes = getattr(stat_result, 'st_file_attributes', 0)
    reparse_flag = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)
    if attributes & reparse_flag:
        raise _OutputOwnershipError(
            f'{label} may not be a Windows reparse point: {path}')


def _reject_reparse_path_components(path):
    current = Path(os.path.abspath(path))
    while True:
        try:
            _reject_reparse_point(
                current, current.lstat(), 'Merger output path component')
        except OSError as exc:
            raise _OutputOwnershipError(
                f'Unable to inspect Merger output path component {current}: '
                f'{exc}') from exc
        parent = current.parent
        if parent == current:
            break
        current = parent


def _windows_filesystem_name(root):
    filesystem_name = ctypes.create_unicode_buffer(261)
    if not ctypes.windll.kernel32.GetVolumeInformationW(
            root, None, 0, None, None, None,
            filesystem_name, len(filesystem_name)):
        raise _OutputOwnershipError(
            f'Unable to identify the output filesystem for {root}.')
    return filesystem_name.value


def _canonical_output_directory(path):
    if os.name != 'nt':
        raise _OutputOwnershipError(
            'Merger output ownership currently requires Windows byte-range locks.')

    path = Path(path)
    try:
        path_stat = path.stat()
        path_lstat = path.lstat()
    except OSError as exc:
        raise _OutputOwnershipError(
            f'Unable to identify Merger output directory {path}: {exc}') from exc
    if not stat.S_ISDIR(path_stat.st_mode):
        raise _OutputOwnershipError(
            f'Merger output target is not a directory: {path}')
    _reject_reparse_path_components(path)
    _reject_reparse_point(path, path_lstat, 'Merger output directory')

    try:
        canonical_path = path.resolve(strict=True)
        canonical_stat = canonical_path.stat()
    except OSError as exc:
        raise _OutputOwnershipError(
            f'Unable to resolve Merger output directory {path}: {exc}') from exc
    _reject_reparse_point(
        canonical_path, canonical_path.lstat(), 'Canonical output directory')
    drive_type = ctypes.windll.kernel32.GetDriveTypeW(canonical_path.anchor)
    if drive_type == 4:  # DRIVE_REMOTE
        raise _OutputOwnershipError(
            'Merger output ownership does not support network filesystems; '
            f'use local output directories instead of {canonical_path}.')
    if drive_type in (0, 1):  # DRIVE_UNKNOWN / DRIVE_NO_ROOT_DIR
        raise _OutputOwnershipError(
            f'Unable to validate the output filesystem for {canonical_path}.')
    filesystem_name = _windows_filesystem_name(canonical_path.anchor)
    if filesystem_name.upper() != 'NTFS':
        raise _OutputOwnershipError(
            'Merger output ownership is qualified only for local NTFS '
            f'filesystems; {canonical_path} uses '
            f'{filesystem_name or "an unidentified filesystem"}.')
    identity = _filesystem_identity(canonical_stat)
    if identity != _filesystem_identity(path_stat):
        raise _OutputOwnershipError(
            f'Output directory identity changed while resolving {path}.')
    return {
        'path': str(canonical_path),
        'identity': identity,
        'lock_path': str(canonical_path / _MERGER_OWNERSHIP_FILENAME),
    }


def _open_ownership_lock(directory, *, create):
    flags = os.O_RDWR | getattr(os, 'O_BINARY', 0)
    if create:
        flags |= os.O_CREAT
    try:
        descriptor = os.open(directory['lock_path'], flags, 0o600)
        stream = os.fdopen(descriptor, 'r+b', buffering=0)
    except OSError as exc:
        raise _OutputOwnershipError(
            f"Unable to open Merger ownership lock in {directory['path']}: "
            f'{exc}') from exc

    try:
        lock_stat = os.fstat(stream.fileno())
        _reject_reparse_point(
            directory['lock_path'], lock_stat, 'Merger ownership lock')
        if not stat.S_ISREG(lock_stat.st_mode) or lock_stat.st_nlink != 1:
            raise _OutputOwnershipError(
                'Merger ownership lock must be a non-linked regular file: '
                + directory['lock_path'])
        if lock_stat.st_size < _LOCK_METADATA_OFFSET:
            stream.seek(0, os.SEEK_END)
            stream.write(b'\0' * (_LOCK_METADATA_OFFSET - lock_stat.st_size))
            stream.flush()
            os.fsync(stream.fileno())
        return stream, _filesystem_identity(os.fstat(stream.fileno()))
    except BaseException:
        stream.close()
        raise


def _try_lock_range(stream, offset):
    stream.seek(offset)
    try:
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        return True
    except OSError:
        return False


def _unlock_range(stream, offset):
    stream.seek(offset)
    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def _lock_range_until(stream, offset, deadline, description):
    while not _try_lock_range(stream, offset):
        if time.monotonic() >= deadline:
            raise _OutputOwnershipError(
                f'Timed out waiting for {description}; the output directory '
                'is owned by another Merger run.')
        time.sleep(min(
            _MERGER_LOCK_RETRY_INTERVAL,
            max(0.0, deadline - time.monotonic())))


def _write_run_identity(stream, run_token):
    payload = json.dumps(
        {'version': 1, 'run_token': run_token}, sort_keys=True).encode('ascii')
    stream.seek(_LOCK_METADATA_OFFSET)
    stream.write(payload)
    stream.truncate(_LOCK_METADATA_OFFSET + len(payload))
    stream.flush()
    os.fsync(stream.fileno())


def _read_run_identity(stream):
    stream.seek(_LOCK_METADATA_OFFSET)
    try:
        value = json.loads(stream.read().decode('ascii'))
    except Exception as exc:
        raise _OutputOwnershipError(
            'Merger ownership metadata is missing or invalid.') from exc
    if (value.get('version') != 1 or
            not isinstance(value.get('run_token'), str)):
        raise _OutputOwnershipError('Merger ownership metadata is invalid.')
    return value['run_token']


class _OutputOwnership:
    def __init__(self, run_token, lock_token, entries):
        self.run_token = run_token or lock_token
        self._lock_token = lock_token
        self._entries = entries
        self._closed = False

    def worker_spec(self):
        return {
            'run_token': self.run_token,
            'lock_token': self._lock_token,
            'directories': [
                {
                    'path': entry['directory']['path'],
                    'identity': entry['directory']['identity'],
                    'lock_path': entry['directory']['lock_path'],
                    'lock_identity': entry['lock_identity'],
                }
                for entry in self._entries
            ],
        }

    def close(self):
        if self._closed:
            return
        self._closed = True
        errors = []
        for entry in reversed(self._entries):
            stream = entry['stream']
            try:
                _unlock_range(stream, _RUN_LOCK_OFFSET)
            except OSError as exc:
                errors.append(f'run-lock release failed: {exc}')
            try:
                stream.close()
            except OSError as exc:
                errors.append(f'lock-handle close failed: {exc}')
        self._entries = []
        if errors:
            raise _OutputOwnershipError(
                'Merger ownership cleanup was incomplete: ' +
                '; '.join(errors))

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _acquire_output_ownership(output_path, output_mask_path,
                              timeout=_MERGER_LOCK_TIMEOUT, *, run_token=None):
    if run_token is not None and not _is_hex_token(run_token, 32):
        raise _OutputOwnershipError('Invalid explicit Merger owner token.')
    directories_by_identity = {}
    for path in (output_path, output_mask_path):
        directory = _canonical_output_directory(path)
        directories_by_identity.setdefault(directory['identity'], directory)
    directories = sorted(
        directories_by_identity.values(), key=lambda value: value['identity'])
    deadline = time.monotonic() + max(0.0, float(timeout))
    entries = []
    operation_locked = []
    run_locked = []
    # A caller can reuse a transaction ID. Only a fresh lock ID can
    # distinguish workers from successive owners of the same directories.
    lock_token = uuid.uuid4().hex
    try:
        for directory in directories:
            stream, lock_identity = _open_ownership_lock(directory, create=True)
            entry = {
                'directory': directory,
                'stream': stream,
                'lock_identity': lock_identity,
            }
            entries.append(entry)

        # A replacement first takes every publication barrier, then attempts
        # every run lock without waiting while retaining those barriers.  If an
        # active host still owns any run lock, all locks are relinquished before
        # retrying.  Consequently a worker holding the barriers can never
        # mistake a replacement's run lock for its original host, while an
        # active host's workers retain opportunities to publish between retries.
        while True:
            operation_locked = []
            run_locked = []
            for entry in entries:
                if not _try_lock_range(
                        entry['stream'], _OPERATION_LOCK_OFFSET):
                    break
                operation_locked.append(entry)

            if len(operation_locked) == len(entries):
                for entry in entries:
                    if not _try_lock_range(entry['stream'], _RUN_LOCK_OFFSET):
                        break
                    run_locked.append(entry)

            if (len(operation_locked) == len(entries) and
                    len(run_locked) == len(entries)):
                break

            for entry in reversed(run_locked):
                _unlock_range(entry['stream'], _RUN_LOCK_OFFSET)
            for entry in reversed(operation_locked):
                _unlock_range(entry['stream'], _OPERATION_LOCK_OFFSET)
            run_locked = []
            operation_locked = []

            if time.monotonic() >= deadline:
                raise _OutputOwnershipError(
                    'Timed out waiting for exclusive Merger ownership; an '
                    'output directory is owned by another Merger run.')
            time.sleep(min(
                _MERGER_LOCK_RETRY_INTERVAL,
                max(0.0, deadline - time.monotonic())))

        # The generation becomes valid while every run lock and operation
        # barrier is held.  Workers cannot inspect a partially published
        # generation, and any write failure unwinds all ownership.
        for entry in entries:
            _write_run_identity(entry['stream'], lock_token)
    except BaseException as exc:
        cleanup_errors = []
        for entry in reversed(operation_locked):
            try:
                _unlock_range(entry['stream'], _OPERATION_LOCK_OFFSET)
            except OSError as cleanup_exc:
                cleanup_errors.append(
                    f'operation-lock release failed: {cleanup_exc}')
        for entry in reversed(run_locked):
            try:
                _unlock_range(entry['stream'], _RUN_LOCK_OFFSET)
            except OSError as cleanup_exc:
                cleanup_errors.append(
                    f'run-lock release failed: {cleanup_exc}')
        for entry in reversed(entries):
            stream = entry['stream']
            try:
                stream.close()
            except OSError as cleanup_exc:
                cleanup_errors.append(
                    f'lock-handle close failed: {cleanup_exc}')
        if cleanup_errors:
            raise _OutputOwnershipError(
                'Merger ownership acquisition failed and cleanup was '
                'incomplete: ' + '; '.join(cleanup_errors)) from exc
        raise
    else:
        unlock_errors = []
        for entry in reversed(operation_locked):
            try:
                _unlock_range(entry['stream'], _OPERATION_LOCK_OFFSET)
            except OSError as exc:
                unlock_errors.append(str(exc))
        if unlock_errors:
            for entry in entries:
                try:
                    entry['stream'].close()
                except OSError as exc:
                    unlock_errors.append(str(exc))
            raise _OutputOwnershipError(
                'Unable to release Merger ownership transfer barriers: ' +
                '; '.join(unlock_errors))
        return _OutputOwnership(run_token, lock_token, entries)


def _shutdown_merger_workers_bounded(
        clis, timeout=_MERGER_WORKER_SHUTDOWN_TIMEOUT):
    deadline = time.monotonic() + max(0.0, float(timeout))
    processes = []
    errors = []

    for cli in clis:
        process = getattr(cli, 'p', None)
        if process is None or process in processes:
            continue
        processes.append(process)
        try:
            if process.is_alive():
                process.terminate()
        except Exception as exc:
            errors.append(f'worker termination failed: {exc}')

    soft_deadline = time.monotonic() + max(
        0.0, (deadline - time.monotonic()) / 2.0)
    for process in processes:
        try:
            process.join(max(0.0, soft_deadline - time.monotonic()))
        except Exception as exc:
            errors.append(f'worker join failed: {exc}')

    for process in processes:
        try:
            if process.is_alive():
                kill = getattr(process, 'kill', None)
                if kill is None:
                    errors.append('worker remained alive and has no kill method')
                else:
                    kill()
        except Exception as exc:
            errors.append(f'worker kill failed: {exc}')

    for process in processes:
        try:
            process.join(max(0.0, deadline - time.monotonic()))
        except Exception as exc:
            errors.append(f'worker final join failed: {exc}')
        try:
            if process.is_alive():
                errors.append('worker remained alive after bounded shutdown')
        except Exception as exc:
            errors.append(f'unable to confirm worker exit: {exc}')

    return errors


def _shutdown_left_unconfirmed_workers(errors):
    return any(
        error.startswith('worker remained alive') or
        error.startswith('unable to confirm worker exit') or
        error.startswith('bounded worker shutdown failed')
        for error in errors)


@contextlib.contextmanager
def _operation_ownership(ownership_spec, timeout=_MERGER_LOCK_TIMEOUT):
    if ownership_spec is None:
        yield
        return

    directories = sorted(
        ownership_spec['directories'], key=lambda value: tuple(value['identity']))
    deadline = time.monotonic() + max(0.0, float(timeout))
    entries = []
    try:
        for directory in directories:
            current = _canonical_output_directory(directory['path'])
            if tuple(current['identity']) != tuple(directory['identity']):
                raise _OutputOwnershipError(
                    'Merger output directory identity changed before publication.')
            stream, lock_identity = _open_ownership_lock(current, create=False)
            entry = {'stream': stream, 'locked': False}
            entries.append(entry)
            if tuple(lock_identity) != tuple(directory['lock_identity']):
                raise _OutputOwnershipError(
                    'Merger ownership lock identity changed; refusing publication.')
            _lock_range_until(
                stream, _OPERATION_LOCK_OFFSET, deadline,
                f"Merger publication access for {directory['path']}")
            entry['locked'] = True

        for entry in entries:
            stream = entry['stream']
            if _read_run_identity(stream) != ownership_spec['lock_token']:
                raise _OutputOwnershipError(
                    'Refusing publication from a stale Merger worker after '
                    'ownership transferred to another run.')
            if _try_lock_range(stream, _RUN_LOCK_OFFSET):
                _unlock_range(stream, _RUN_LOCK_OFFSET)
                raise _OutputOwnershipError(
                    'Merger host ownership was lost; refusing worker publication.')
        yield
    finally:
        cleanup_errors = []
        for entry in reversed(entries):
            if entry['locked']:
                try:
                    _unlock_range(entry['stream'], _OPERATION_LOCK_OFFSET)
                except OSError as exc:
                    cleanup_errors.append(
                        f'operation-lock release failed: {exc}')
            try:
                entry['stream'].close()
            except OSError as exc:
                cleanup_errors.append(f'lock-handle close failed: {exc}')
        if cleanup_errors:
            raise _OutputOwnershipError(
                'Merger publication ownership cleanup was incomplete: ' +
                '; '.join(cleanup_errors))


def _windows_filename_key(name):
    normalized = unicodedata.normalize('NFC', name).rstrip(' .')
    return normalized.casefold()


def _validate_windows_filename(name):
    if type(name) is not str or not name or name != Path(name).name:
        raise _OutputPublicationError(
            f'Invalid Merger output filename: {name!r}.')
    if any(ord(ch) < 32 or ch in '<>:"/\\|?*' for ch in name):
        raise _OutputPublicationError(
            f'Unsupported Windows Merger output filename: {name!r}.')
    trimmed = unicodedata.normalize('NFC', name).rstrip(' .')
    if not trimmed:
        raise _OutputPublicationError(
            f'Unsupported Windows Merger output filename: {name!r}.')
    basename = trimmed.split('.', 1)[0].casefold()
    reserved = {'con', 'prn', 'aux', 'nul'}
    reserved.update(f'{prefix}{number}' for prefix in ('com', 'lpt')
                    for number in range(1, 10))
    reserved.update(f'{prefix}{number}' for prefix in ('com', 'lpt')
                    for number in ('¹', '²', '³'))
    if basename in reserved or trimmed.casefold().startswith(_MERGER_INTERNAL_PREFIX):
        raise _OutputPublicationError(
            f'Reserved Merger output filename: {name!r}.')
    return _windows_filename_key(trimmed)


def _validate_output_targets(frames, output_path, output_mask_path,
                             ownership_spec):
    directories = ownership_spec['directories']
    identities = {tuple(value['identity']): value for value in directories}
    output_directory = _canonical_output_directory(output_path)
    mask_directory = _canonical_output_directory(output_mask_path)
    if (tuple(output_directory['identity']) not in identities or
            tuple(mask_directory['identity']) not in identities):
        raise _OutputOwnershipError(
            'Merger output directory identity changed during validation.')

    seen = {}
    target_names = []
    for frame in frames:
        name = f'{Path(frame.frame_info.filepath).stem}.png'
        key = _validate_windows_filename(name)
        if key in seen:
            raise _OutputPublicationError(
                'Duplicate or Windows-colliding Merger frame targets: '
                f'{seen[key]!r} and {name!r}.')
        seen[key] = name
        target_names.append((name, key))

    if output_directory['identity'] == mask_directory['identity']:
        raise _OutputPublicationError(
            'Merger image and mask targets resolve to the same final identity; '
            'distinct physical output directories are required.')

    for name, _key in target_names:
        image_target = Path(output_directory['path']) / name
        mask_target = Path(mask_directory['path']) / name
        if image_target.exists() and mask_target.exists():
            image_stat = image_target.stat()
            mask_stat = mask_target.stat()
            if _filesystem_identity(image_stat) == _filesystem_identity(mask_stat):
                raise _OutputPublicationError(
                    f'Merger image and mask target {name!r} are the same file.')


def _is_hex_token(value, length):
    return (type(value) is str and len(value) == length and
            all(ch in '0123456789abcdef' for ch in value))


def _windows_path_key(path):
    path = str(path)
    if path.startswith('\\\\?\\UNC\\'):
        path = '\\\\' + path[8:]
    elif path.startswith('\\\\?\\'):
        path = path[4:]
    return unicodedata.normalize(
        'NFC', os.path.normcase(os.path.normpath(os.path.abspath(path))))


def _win32_error(operation, filepath):
    error = ctypes.get_last_error()
    cause = ctypes.WinError(error)
    return _OutputPublicationError(
        f'{operation} for Merger output {filepath}: {cause}')


def _final_path_from_handle(handle, filepath):
    size = 260
    while True:
        buffer = ctypes.create_unicode_buffer(size)
        length = _GET_FINAL_PATH_NAME_BY_HANDLE_W(
            handle, buffer, size, _FILE_NAME_NORMALIZED | _VOLUME_NAME_DOS)
        if length == 0:
            raise _win32_error(
                'Unable to resolve protected handle pathname', filepath)
        if length < size:
            return buffer.value
        size = length


def _protected_file_information(stream, filepath, expected_path, label):
    handle = msvcrt.get_osfhandle(stream.fileno())
    if _GET_FILE_TYPE(handle) != _FILE_TYPE_DISK:
        raise _OutputPublicationError(
            f'{label} is not an ordinary disk file: {filepath}.')

    info = _ByHandleFileInformation()
    if not _GET_FILE_INFORMATION_BY_HANDLE(handle, ctypes.byref(info)):
        raise _win32_error(
            f'Unable to inspect protected {label}', filepath)
    if info.dwFileAttributes & _FILE_ATTRIBUTE_REPARSE_POINT:
        raise _OutputPublicationError(
            f'{label} may not be a Windows reparse point: {filepath}.')
    if info.dwFileAttributes & _FILE_ATTRIBUTE_DIRECTORY:
        raise _OutputPublicationError(
            f'{label} is not a regular file: {filepath}.')
    if info.nNumberOfLinks != 1:
        raise _OutputPublicationError(
            f'{label} must have exactly one hard link: {filepath}.')

    file_stat = os.fstat(stream.fileno())
    if not stat.S_ISREG(file_stat.st_mode):
        raise _OutputPublicationError(
            f'{label} is not a regular file: {filepath}.')
    final_path = _final_path_from_handle(handle, filepath)
    if _windows_path_key(final_path) != _windows_path_key(expected_path):
        raise _OutputPublicationError(
            f'{label} protected handle pathname does not match the expected '
            f'final path: {filepath}.')

    return {
        'identity': (
            int(info.dwVolumeSerialNumber),
            (int(info.nFileIndexHigh) << 32) | int(info.nFileIndexLow)),
        'size': ((int(info.nFileSizeHigh) << 32) |
                 int(info.nFileSizeLow)),
        'links': int(info.nNumberOfLinks),
        'attributes': int(info.dwFileAttributes),
        'final_path': _windows_path_key(final_path),
    }


@contextlib.contextmanager
def _open_protected_output(filepath, label):
    filepath = Path(filepath)
    handle = _CREATE_FILE_W(
        str(filepath), _GENERIC_READ, _FILE_SHARE_READ, None,
        _OPEN_EXISTING, _FILE_FLAG_OPEN_REPARSE_POINT, None)
    if handle == _INVALID_HANDLE_VALUE:
        raise _win32_error('Unable to acquire protected read access', filepath)

    descriptor = None
    stream = None
    try:
        flags = (os.O_RDONLY | getattr(os, 'O_BINARY', 0) |
                 getattr(os, 'O_NOINHERIT', 0))
        try:
            descriptor = msvcrt.open_osfhandle(handle, flags)
        except BaseException:
            _CLOSE_HANDLE(handle)
            handle = None
            raise
        handle = None  # The CRT descriptor now owns the Win32 handle.
        try:
            stream = os.fdopen(descriptor, 'rb', buffering=0)
        except BaseException:
            os.close(descriptor)
            descriptor = None
            raise
        descriptor = None  # The Python file object now owns the descriptor.
        with stream:
            yield stream
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if handle is not None:
            _CLOSE_HANDLE(handle)


def _read_protected_output_bytes(stream, filepath, label):
    try:
        stream.seek(0)
        return stream.read()
    except OSError as exc:
        raise _OutputPublicationError(
            f'Unable to read protected {label} {filepath}: {exc}') from exc


def _bytes_identity(data):
    return {
        'size': len(data),
        'sha256': hashlib.sha256(data).hexdigest(),
    }


def _validate_unique_regular_file_stat(filepath, file_stat, label):
    attributes = getattr(file_stat, 'st_file_attributes', 0)
    reparse_flag = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)
    if attributes & reparse_flag:
        raise _OutputPublicationError(
            f'{label} may not be a Windows reparse point: {filepath}.')
    if not stat.S_ISREG(file_stat.st_mode):
        raise _OutputPublicationError(
            f'{label} is not a regular file: {filepath}.')
    if file_stat.st_nlink != 1:
        raise _OutputPublicationError(
            f'{label} must have exactly one hard link: {filepath}.')
    try:
        return _filesystem_identity(file_stat)
    except _OutputOwnershipError as exc:
        raise _OutputPublicationError(
            f'{label} has no stable filesystem identity: {filepath}.') from exc


def _read_unique_regular_bytes(filepath, label):
    filepath = Path(filepath)
    try:
        with open(filepath, 'rb') as stream:
            before_stat = os.fstat(stream.fileno())
            before_identity = _validate_unique_regular_file_stat(
                filepath, before_stat, label)
            data = stream.read()
            after_stat = os.fstat(stream.fileno())
            after_identity = _validate_unique_regular_file_stat(
                filepath, after_stat, label)
        path_stat = filepath.lstat()
        path_identity = _validate_unique_regular_file_stat(
            filepath, path_stat, label)
    except FileNotFoundError:
        raise
    except _OutputPublicationError:
        raise
    except OSError as exc:
        raise _OutputPublicationError(
            f'Unable to inspect or read {label} {filepath}: {exc}') from exc
    if not (before_identity == after_identity == path_identity):
        raise _OutputPublicationError(
            f'{label} identity changed while it was read: {filepath}.')
    return data


def _validate_unique_regular_path(filepath, label):
    filepath = Path(filepath)
    try:
        file_stat = filepath.lstat()
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise _OutputPublicationError(
            f'Unable to inspect {label} {filepath}: {exc}') from exc
    return _validate_unique_regular_file_stat(filepath, file_stat, label)


def _unlink_unique_regular_file(filepath, label):
    _validate_unique_regular_path(filepath, label)
    filepath.unlink()


def _read_bytes_identity(filepath, label='Merger file'):
    data = _read_unique_regular_bytes(filepath, label)
    return data, _bytes_identity(data)


def _decoded_png_shape(data, label):
    try:
        encoded = np.frombuffer(data, dtype=np.uint8)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    except Exception as exc:
        raise _OutputPublicationError(
            f'Unable to decode Merger PNG {label}: {exc}') from exc
    if encoded.size == 0 or decoded is None or decoded.size == 0:
        raise _OutputPublicationError(
            f'Merger PNG is empty or invalid: {label}.')
    if decoded.ndim == 2:
        height, width = decoded.shape
        channels = 1
    elif decoded.ndim == 3:
        height, width, channels = decoded.shape
    else:
        raise _OutputPublicationError(
            f'Merger PNG has an unsupported shape: {label}.')
    return {
        'height': int(height),
        'width': int(width),
        'channels': int(channels),
    }


def _new_png_identity(data, label):
    return {**_bytes_identity(data), **_decoded_png_shape(data, label)}


def _pair_identity_from_committed_record(record):
    if type(record) is not dict or record.get('state') != 'committed':
        raise _OutputPublicationError(
            'Merger pair identity requires a committed transaction.')
    image = record['targets']['image']
    mask = record['targets']['mask']
    return {
        'version': _MERGER_PAIR_IDENTITY_VERSION,
        'generation_token': record['token'],
        'image_name': image['name'],
        'mask_name': mask['name'],
        'image_size': image['new']['size'],
        'mask_size': mask['new']['size'],
        'image_sha256': image['new']['sha256'],
        'mask_sha256': mask['new']['sha256'],
        'image_height': image['new']['height'],
        'image_width': image['new']['width'],
        'image_channels': image['new']['channels'],
        'mask_height': mask['new']['height'],
        'mask_width': mask['new']['width'],
        'mask_channels': mask['new']['channels'],
    }


def _pair_identity_metadata_error(value, image_name, mask_name):
    required = {
        'version', 'generation_token', 'image_name', 'mask_name',
        'image_size', 'mask_size',
        'image_sha256', 'mask_sha256',
        'image_height', 'image_width', 'image_channels',
        'mask_height', 'mask_width', 'mask_channels',
    }
    if type(value) is not dict or set(value) != required:
        return 'pair integrity metadata is missing or malformed'
    if (type(value['version']) is not int or
            value['version'] != _MERGER_PAIR_IDENTITY_VERSION):
        return 'pair integrity metadata version is unsupported'
    if not _is_hex_token(value['generation_token'], 32):
        return 'pair publication generation token is invalid'
    if (type(value['image_name']) is not str or
            type(value['mask_name']) is not str or
            value['image_name'] != image_name or
            value['mask_name'] != mask_name):
        return 'saved output filenames do not match the current frame mapping'
    if (not _is_hex_token(value['image_sha256'], 64) or
            not _is_hex_token(value['mask_sha256'], 64)):
        return 'saved output SHA-256 metadata is invalid'
    for side, expected_channels in (('image', 3), ('mask', 1)):
        if (type(value[f'{side}_size']) is not int or
                value[f'{side}_size'] <= 0):
            return f'saved {side} byte size is invalid'
        if (type(value[f'{side}_height']) is not int or
                value[f'{side}_height'] <= 0 or
                type(value[f'{side}_width']) is not int or
                value[f'{side}_width'] <= 0 or
                type(value[f'{side}_channels']) is not int or
                value[f'{side}_channels'] != expected_channels):
            return f'saved {side} dimensions or channels are invalid'
    if (value['image_height'], value['image_width']) != (
            value['mask_height'], value['mask_width']):
        return 'saved image and mask dimensions do not match'
    return None


def _verify_saved_output_member(value, side, filepath, data):
    mismatch = f'saved {side} output identity does not match'
    if (len(data) != value[f'{side}_size'] or
            hashlib.sha256(data).hexdigest() != value[f'{side}_sha256']):
        return False, mismatch
    shape = _decoded_png_shape(data, f'{side} {filepath.name}')
    if any(shape[key] != value[f'{side}_{key}']
           for key in ('height', 'width', 'channels')):
        return False, mismatch
    return True, None


def _verify_saved_output_pair(
        value, image_path, mask_path, *, on_verified=None):
    image_path = Path(image_path)
    mask_path = Path(mask_path)
    metadata_error = _pair_identity_metadata_error(
        value, image_path.name, mask_path.name)
    if metadata_error is not None:
        return False, metadata_error

    try:
        image_directory = _canonical_output_directory(image_path.parent)
        mask_directory = _canonical_output_directory(mask_path.parent)
        expected_image_path = Path(image_directory['path']) / image_path.name
        expected_mask_path = Path(mask_directory['path']) / mask_path.name

        # The nested contexts intentionally acquire both restrictive handles
        # before either member is read or trusted.  FILE_SHARE_READ permits
        # compatible readers but denies ordinary write, delete, rename and
        # replacement access until both contexts leave.
        with _open_protected_output(
                expected_image_path, 'Saved Merger image output') as image_stream:
            with _open_protected_output(
                    expected_mask_path, 'Saved Merger mask output') as mask_stream:
                image_before = _protected_file_information(
                    image_stream, image_path, expected_image_path,
                    'Saved Merger image output')
                mask_before = _protected_file_information(
                    mask_stream, mask_path, expected_mask_path,
                    'Saved Merger mask output')
                if image_before['identity'] == mask_before['identity']:
                    raise _OutputPublicationError(
                        'Saved Merger image and mask outputs are the same file.')

                image_data = _read_protected_output_bytes(
                    image_stream, image_path, 'Saved Merger image output')
                mask_data = _read_protected_output_bytes(
                    mask_stream, mask_path, 'Saved Merger mask output')
                for side, filepath, data in (
                        ('image', image_path, image_data),
                        ('mask', mask_path, mask_data)):
                    verified, reason = _verify_saved_output_member(
                        value, side, filepath, data)
                    if not verified:
                        return False, reason

                # Refresh identity, size, link count and final pathname at the
                # last possible point before the caller accepts completion.
                image_after = _protected_file_information(
                    image_stream, image_path, expected_image_path,
                    'Saved Merger image output')
                mask_after = _protected_file_information(
                    mask_stream, mask_path, expected_mask_path,
                    'Saved Merger mask output')
                if image_before != image_after or mask_before != mask_after:
                    raise _OutputPublicationError(
                        'Saved Merger output identity changed during protected '
                        'verification.')
                if (image_after['size'] != len(image_data) or
                        mask_after['size'] != len(mask_data)):
                    raise _OutputPublicationError(
                        'Saved Merger output size changed during protected '
                        'verification.')
                if on_verified is not None:
                    on_verified()
    except FileNotFoundError:
        return False, 'saved image or mask output is missing'
    except (_OutputPublicationError, _OutputOwnershipError) as exc:
        return False, str(exc)
    except OSError as exc:
        return False, f'unable to protect saved output pair: {exc}'
    return True, None


def _same_frame_inputs(current, saved):
    # An alignment edit can change both the landmarks and the motion vectors
    # of neighbouring frames without changing any filenames.
    def same_info(left, right):
        return (left.filepath == right.filepath
                and left.motion_deg == right.motion_deg
                and left.motion_power == right.motion_power
                and len(left.landmarks_list) == len(right.landmarks_list)
                and all(np.array_equal(x, y)
                        for x, y in zip(left.landmarks_list, right.landmarks_list)))

    def same_neighbors(left, right):
        left, right = left or (), right or ()
        return len(left) == len(right) and all(same_info(x, y) for x, y in zip(left, right))

    if not (same_info(current.frame_info, saved.frame_info)
            and same_neighbors(current.prev_temporal_frame_infos, saved.prev_temporal_frame_infos)
            and same_neighbors(current.next_temporal_frame_infos, saved.next_temporal_frame_infos)):
        return False

    # Older sessions can restore settings, but cannot establish which pixels were used.
    digest = getattr(saved, 'source_digest', None)
    if not isinstance(digest, bytes):
        return False
    try:
        with open(current.frame_info.filepath, 'rb') as source:
            return hashlib.file_digest(source, 'sha256').digest() == digest
    except OSError:
        return False


def _saved_session_indexes_are_consistent(frames, pending, completed):
    if type(pending) is not list or type(completed) is not list:
        return False
    if (any(type(value) is not int for value in pending + completed) or
            len(set(pending)) != len(pending) or
            len(set(completed)) != len(completed) or
            set(pending) & set(completed)):
        return False
    count = len(frames)
    if pending + completed and any(
            value < 0 or value >= count for value in pending + completed):
        return False
    if set(pending) | set(completed) != set(range(count)):
        return False
    if completed != list(range(len(completed))):
        return False
    if pending != list(range(len(completed), count)):
        return False
    return all(frames[idx].is_done for idx in completed)


def _absent_original_identity():
    return {'exists': False, 'size': None, 'sha256': None}


def _snapshot_original(filepath):
    try:
        _data, identity = _read_bytes_identity(
            filepath, 'Merger final target')
    except FileNotFoundError:
        return _absent_original_identity()
    return {'exists': True, **identity}


def _validate_original_identity(value, label):
    if type(value) is not dict or set(value) != {'exists', 'size', 'sha256'}:
        raise _OutputPublicationError(
            f'Invalid original identity in Merger transaction {label}.')
    if type(value['exists']) is not bool:
        raise _OutputPublicationError(
            f'Invalid original existence flag in Merger transaction {label}.')
    if value['exists']:
        if (type(value['size']) is not int or value['size'] < 0 or
                not _is_hex_token(value['sha256'], 64)):
            raise _OutputPublicationError(
                f'Invalid original byte identity in Merger transaction {label}.')
    elif value['size'] is not None or value['sha256'] is not None:
        raise _OutputPublicationError(
            f'Absent original has byte identity in Merger transaction {label}.')


def _validate_new_identity(value, label):
    required = {'size', 'sha256', 'height', 'width', 'channels'}
    if type(value) is not dict or set(value) != required:
        raise _OutputPublicationError(
            f'Invalid new identity in Merger transaction {label}.')
    if (type(value['size']) is not int or value['size'] <= 0 or
            not _is_hex_token(value['sha256'], 64) or
            type(value['height']) is not int or value['height'] <= 0 or
            type(value['width']) is not int or value['width'] <= 0 or
            type(value['channels']) is not int or
            value['channels'] not in (1, 3, 4)):
        raise _OutputPublicationError(
            f'Invalid new PNG identity in Merger transaction {label}.')


def _transaction_paths(record, output_path, output_mask_path):
    token = record.get('token') if type(record) is dict else None
    targets = record.get('targets') if type(record) is dict else None
    if (not _is_hex_token(token, 32) or type(targets) is not dict or
            type(targets.get('image')) is not dict or
            type(targets.get('mask')) is not dict):
        raise _OutputPublicationError('Invalid Merger transaction path metadata.')
    image_name = targets['image'].get('name')
    mask_name = targets['mask'].get('name')
    if (type(image_name) is not str or Path(image_name).name != image_name or
            type(mask_name) is not str or Path(mask_name).name != mask_name):
        raise _OutputPublicationError('Invalid Merger transaction target name.')

    output_path = Path(output_path)
    output_mask_path = Path(output_mask_path)
    artifact = lambda root, role: root / (
        f'{_MERGER_ARTIFACT_PREFIX}{token}__{role}')
    return {
        'marker': output_path / f'{_MERGER_TXN_PREFIX}{token}.json',
        'image_final': output_path / image_name,
        'mask_final': output_mask_path / mask_name,
        'image_temp': artifact(output_path, 'image-new'),
        'mask_temp': artifact(output_mask_path, 'mask-new'),
        'image_backup': artifact(output_path, 'image-old'),
        'mask_backup': artifact(output_mask_path, 'mask-old'),
        'image_restore': artifact(output_path, 'image-restore'),
        'mask_restore': artifact(output_mask_path, 'mask-restore'),
        'record_update': artifact(output_path, 'record-update'),
    }


def _validate_transaction_record(
        record, marker, output_directory, mask_directory,
        expected_target_names=None):
    version = record.get('version') if type(record) is dict else None
    if (type(record) is not dict or
            type(version) is not int or
            version not in _MERGER_TXN_RECOVERY_VERSIONS):
        raise _OutputPublicationError(
            f'Unsupported Merger output transaction version in {marker.name}.')
    required = {'version', 'state', 'token', 'owner_run_token', 'targets'}
    if version == 3:
        required |= {'publisher_pid', 'publisher_creation_ticks'}
    if set(record) != required:
        raise _OutputPublicationError(
            'Invalid or unexpected Merger transaction record fields.')
    if version == 3 and (
            type(record['publisher_pid']) is not int or
            not 1 <= record['publisher_pid'] <= 0xffffffff or
            type(record['publisher_creation_ticks']) is not int or
            not 1 <= record['publisher_creation_ticks'] <= 0xffffffffffffffff):
        raise _OutputPublicationError(
            f'Invalid Merger transaction publisher identity in {marker.name}.')
    if record['state'] not in ('prepared', 'committed', 'rolled_back'):
        raise _OutputPublicationError(
            f'Invalid Merger transaction state in {marker.name}.')
    if (not _is_hex_token(record['token'], 32) or
            not _is_hex_token(record['owner_run_token'], 32)):
        raise _OutputPublicationError(
            f'Invalid Merger transaction token in {marker.name}.')
    expected_marker_name = f'{_MERGER_TXN_PREFIX}{record["token"]}.json'
    if marker.name != expected_marker_name:
        raise _OutputPublicationError(
            f'Merger transaction filename token mismatch: {marker.name}.')
    if (output_directory['identity'] == mask_directory['identity'] or
            type(record['targets']) is not dict or
            set(record['targets']) != {'image', 'mask'}):
        raise _OutputPublicationError(
            f'Invalid Merger transaction target directories in {marker.name}.')

    expected_keys = None
    if expected_target_names is not None:
        expected_keys = {
            _windows_filename_key(name) for name in expected_target_names}

    target_required = {'name', 'directory_identity', 'original', 'new'}
    for side, directory in (
            ('image', output_directory), ('mask', mask_directory)):
        target = record['targets'][side]
        if type(target) is not dict or set(target) != target_required:
            raise _OutputPublicationError(
                f'Invalid Merger transaction {side} target fields.')
        name_key = _validate_windows_filename(target['name'])
        if Path(target['name']).suffix.casefold() != '.png':
            raise _OutputPublicationError(
                f'Invalid Merger transaction target extension: {target["name"]}.')
        identity = target['directory_identity']
        if (type(identity) is not list or len(identity) != 2 or
                any(type(value) is not int for value in identity) or
                tuple(identity) != tuple(directory['identity'])):
            raise _OutputPublicationError(
                f'Unexpected Merger transaction {side} directory identity.')
        if expected_keys is not None and name_key not in expected_keys:
            raise _OutputPublicationError(
                f'Merger transaction target is not in the expected frame set: '
                f'{target["name"]}.')
        _validate_original_identity(target['original'], side)
        _validate_new_identity(target['new'], side)

    image_target = record['targets']['image']
    mask_target = record['targets']['mask']
    if (_windows_filename_key(image_target['name']) !=
            _windows_filename_key(mask_target['name'])):
        raise _OutputPublicationError(
            'Merger transaction image and mask target names do not match.')
    if image_target['new']['channels'] != 3 or mask_target['new']['channels'] != 1:
        raise _OutputPublicationError(
            'Merger transaction has an invalid image/mask channel structure.')
    if (image_target['new']['height'], image_target['new']['width']) != (
            mask_target['new']['height'], mask_target['new']['width']):
        raise _OutputPublicationError(
            'Merger transaction image/mask dimensions do not match.')

    paths = _transaction_paths(
        record, output_directory['path'], mask_directory['path'])
    if paths['marker'] != marker:
        raise _OutputPublicationError(
            f'Unexpected Merger transaction record path: {marker}.')
    return paths


def _write_bytes_checked(
        filepath, data, expected_identity=None, *, allow_empty=False):
    if not data and not allow_empty:
        raise _OutputPublicationError(
            f'Refusing to write empty Merger output data for {filepath.name}.')
    expected_identity = expected_identity or _bytes_identity(data)
    with open(filepath, 'xb') as stream:
        written = stream.write(data)
        if written != len(data):
            raise _OutputPublicationError(
                f'Short Merger output write for {filepath.name}: '
                f'{written}/{len(data)} bytes.')
        stream.flush()
        os.fsync(stream.fileno())
    _actual_data, actual_identity = _read_bytes_identity(filepath)
    if actual_identity != {
            'size': expected_identity['size'],
            'sha256': expected_identity['sha256']}:
        raise _OutputPublicationError(
            f'Merger output identity verification failed for {filepath.name}.')


def _encode_image_checked(final_filepath, image):
    try:
        encoded_ok, encoded = cv2.imencode(final_filepath.suffix, image)
    except Exception as exc:
        raise _OutputPublicationError(
            f'Unable to encode Merger output {final_filepath.name}: {exc}') from exc
    if not encoded_ok or encoded is None or encoded.size == 0:
        raise _OutputPublicationError(
            f'Unable to encode non-empty Merger output {final_filepath.name}.')
    data = encoded.tobytes()
    return data, _new_png_identity(data, final_filepath.name)


def _verify_png_file(filepath, encoded):
    # The encoder already decoded these bytes to check the PNG shape. Compare
    # every read to that same buffer while publishing the pair.
    if _read_unique_regular_bytes(filepath, 'Merger PNG target') != encoded:
        raise _OutputPublicationError(
            f'Merger PNG identity mismatch for {filepath.name}.')


def _copy_file_checked(source, destination, expected_identity):
    data, source_identity = _read_bytes_identity(
        source, 'Merger recovery source')
    expected_bytes = {
        'size': expected_identity['size'],
        'sha256': expected_identity['sha256'],
    }
    if source_identity != expected_bytes:
        raise _OutputPublicationError(
            f'Merger source identity mismatch for {source.name}.')
    _write_bytes_checked(
        destination, data, expected_bytes, allow_empty=True)


def _record_update_matches(update_path, record):
    try:
        pending = json.loads(_read_unique_regular_bytes(
            update_path, 'Merger record-update artifact').decode('utf-8'))
    except _OutputPublicationError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    pending_base = dict(pending) if type(pending) is dict else None
    record_base = dict(record)
    if pending_base is None:
        return False
    pending_state = pending_base.pop('state', None)
    record_base.pop('state', None)
    return (pending_state in ('prepared', 'committed', 'rolled_back') and
            pending_base == record_base)


def _write_transaction_record(marker, record, paths, *, replace=False):
    data = json.dumps(record, sort_keys=True, separators=(',', ':')).encode('utf-8')
    if replace:
        update_path = paths['record_update']
        if update_path.exists():
            if not _record_update_matches(update_path, record):
                raise _OutputPublicationError(
                    f'Unrecognized Merger record-update artifact '
                    f'{update_path.name}.')
            _unlink_unique_regular_file(
                update_path, 'Merger record-update artifact')
        _write_bytes_checked(update_path, data)
        if not _record_update_matches(update_path, record):
            raise _OutputPublicationError(
                f'Merger record-update artifact changed before replacement: '
                f'{update_path.name}.')
        if not _record_update_matches(marker, record):
            raise _OutputPublicationError(
                f'Merger transaction marker changed before record update: '
                f'{marker.name}.')
        os.replace(update_path, marker)
    else:
        _write_bytes_checked(marker, data)


def _marker_matches_record(marker, record):
    try:
        marker_data = _read_unique_regular_bytes(
            marker, 'Merger transaction marker')
        return json.loads(marker_data.decode('utf-8')) == record
    except _OutputPublicationError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False


def _preflight_transaction_artifacts(paths, record):
    errors = []
    attributable = []
    for key in ('image_temp', 'mask_temp', 'image_backup', 'mask_backup',
                'image_restore', 'mask_restore', 'record_update'):
        path = paths[key]
        try:
            try:
                path.lstat()
            except FileNotFoundError:
                continue
            if key == 'record_update':
                is_attributable = _record_update_matches(path, record)
            else:
                side = key.split('_', 1)[0]
                target = record['targets'][side]
                if key.endswith('_temp'):
                    expected = target['new']
                elif target['original']['exists']:
                    expected = target['original']
                else:
                    expected = None
                is_attributable = (
                    expected is not None and
                    _identity_matches(path, expected))
            if is_attributable:
                attributable.append((key, path))
            else:
                role = key.split('_', 1)[1].replace('_', '-')
                errors.append(
                    f'unrecognized recovery artifact {path.name} ({role})')
        except Exception as exc:
            errors.append(f'{path.name}: {exc}')
    return attributable, errors


def _cleanup_transaction(paths, record, *, remove_marker=True):
    errors = []
    if remove_marker:
        try:
            marker_matches = _marker_matches_record(paths['marker'], record)
        except Exception as exc:
            return [f'{paths["marker"].name}: {exc}']
        if not marker_matches:
            return [f'unrecognized or missing transaction marker '
                    f'{paths["marker"].name}']
    removable, artifact_errors = _preflight_transaction_artifacts(paths, record)
    errors.extend(artifact_errors)
    if errors:
        return errors
    for key, path in removable:
        try:
            if key == 'record_update':
                if not _record_update_matches(path, record):
                    raise _OutputPublicationError(
                        f'Unrecognized Merger record-update artifact {path.name}.')
            else:
                side = key.split('_', 1)[0]
                target = record['targets'][side]
                expected = (target['new'] if key.endswith('_temp') else
                            target['original'] if target['original']['exists']
                            else None)
                if expected is None or not _identity_matches(path, expected):
                    raise _OutputPublicationError(
                        f'Unrecognized recovery artifact {path.name}.')
            _unlink_unique_regular_file(path, 'Merger recovery artifact')
        except Exception as exc:
            errors.append(f'{path.name}: {exc}')
    # The marker is always removed last and only after every critical artifact
    # is gone.  Any interruption therefore leaves the attribution record.
    if remove_marker and not errors:
        try:
            if _marker_matches_record(paths['marker'], record):
                _unlink_unique_regular_file(
                    paths['marker'], 'Merger transaction marker')
            else:
                errors.append(
                    f'unrecognized or missing transaction marker '
                    f'{paths["marker"].name}')
        except Exception as exc:
            errors.append(f"{paths['marker'].name}: {exc}")
    return errors


def _identity_matches(filepath, identity):
    try:
        _data, actual = _read_bytes_identity(
            filepath, 'Merger transaction file')
    except FileNotFoundError:
        return False
    return actual == {'size': identity['size'], 'sha256': identity['sha256']}


def _classify_final(filepath, target):
    try:
        _validate_unique_regular_path(filepath, 'Merger final target')
    except FileNotFoundError:
        return 'ABSENT'
    original = target['original']
    if original['exists'] and _identity_matches(filepath, original):
        return 'ORIGINAL'
    if _identity_matches(filepath, target['new']):
        return 'NEW'
    return 'OTHER'


def _verify_backup(paths, side, target):
    backup = paths[f'{side}_backup']
    original = target['original']
    if not backup.exists() or not _identity_matches(backup, original):
        raise _OutputPublicationError(
            f'Missing or corrupt Merger recovery backup for '
            f'{paths[f"{side}_final"].name}.')


def _restore_original_file(paths, side, target, classification):
    final_path = paths[f'{side}_final']
    original = target['original']
    current_classification = _classify_final(final_path, target)
    if current_classification != classification:
        raise _OutputPublicationError(
            f'{side} final changed after rollback preflight: '
            f'{current_classification}.')
    if original['exists']:
        if classification == 'ORIGINAL':
            return
        if classification != 'NEW':
            raise _OutputPublicationError(
                f'Cannot restore unrecognized {side} final state '
                f'{classification}.')
        backup = paths[f'{side}_backup']
        restore = paths[f'{side}_restore']
        if restore.exists():
            if not _identity_matches(restore, original):
                raise _OutputPublicationError(
                    f'Corrupt Merger restore artifact {restore.name}.')
        else:
            _copy_file_checked(backup, restore, original)
        if not _identity_matches(restore, original):
            raise _OutputPublicationError(
                f'Corrupt Merger restore artifact {restore.name}.')
        _verify_backup(paths, side, target)
        if _classify_final(final_path, target) != 'NEW':
            raise _OutputPublicationError(
                f'{side} final changed before rollback replacement.')
        os.replace(restore, final_path)
        if not _identity_matches(final_path, original):
            raise _OutputPublicationError(
                f'Restored Merger original identity mismatch for {final_path.name}.')
    else:
        if classification == 'ABSENT':
            return
        if classification != 'NEW':
            raise _OutputPublicationError(
                f'Cannot remove unrecognized {side} final state '
                f'{classification}.')
        if _classify_final(final_path, target) != 'NEW':
            raise _OutputPublicationError(
                f'{side} final changed before transaction removal.')
        _unlink_unique_regular_file(final_path, 'Merger transaction-created final')
        if final_path.exists():
            raise _OutputPublicationError(
                f'Unable to remove transaction-created {side} final.')


def _rollback_transaction(record, paths):
    try:
        _attributable, artifact_errors = _preflight_transaction_artifacts(
            paths, record)
        if artifact_errors:
            raise _OutputPublicationError(
                'Unsafe Merger recovery artifact; preserving evidence: ' +
                '; '.join(artifact_errors))
        classifications = {
            side: _classify_final(
                paths[f'{side}_final'], record['targets'][side])
            for side in ('image', 'mask')
        }
        # Preflight every classification and backup before modifying either
        # final.  OTHER and unsafe ABSENT states preserve all evidence.
        for side in ('image', 'mask'):
            target = record['targets'][side]
            classification = classifications[side]
            allowed = (('ORIGINAL', 'NEW') if target['original']['exists']
                       else ('ABSENT', 'NEW'))
            if classification not in allowed:
                raise _OutputPublicationError(
                    f'Ambiguous Merger rollback {side} final state: '
                    f'{classification}; preserving evidence.')
            if target['original']['exists'] and classification == 'NEW':
                _verify_backup(paths, side, target)

        for side in ('image', 'mask'):
            _restore_original_file(
                paths, side, record['targets'][side], classifications[side])

        for side in ('image', 'mask'):
            target = record['targets'][side]
            final_path = paths[f'{side}_final']
            classification = _classify_final(final_path, target)
            expected = 'ORIGINAL' if target['original']['exists'] else 'ABSENT'
            if classification != expected:
                raise _OutputPublicationError(
                    f'Merger rollback verification failed for {side}: '
                    f'{classification}.')

        record['state'] = 'rolled_back'
        _write_transaction_record(
            paths['marker'], record, paths, replace=True)
        return _cleanup_transaction(paths, record)
    except Exception as exc:
        return [f'{type(exc).__name__}: {exc}']


def _publication_directories(image_filepath, mask_filepath, ownership_spec):
    image_directory = _canonical_output_directory(image_filepath.parent)
    mask_directory = _canonical_output_directory(mask_filepath.parent)
    if image_directory['identity'] == mask_directory['identity']:
        raise _OutputPublicationError(
            'Merger image and mask require distinct physical directories.')
    if ownership_spec is not None:
        owned = {
            tuple(value['identity']) for value in ownership_spec['directories']}
        if (tuple(image_directory['identity']) not in owned or
                tuple(mask_directory['identity']) not in owned):
            raise _OutputOwnershipError(
                'Merger publication target is outside owned directories.')
        owner_run_token = ownership_spec['run_token']
    else:
        owner_run_token = uuid.uuid4().hex
    if not _is_hex_token(owner_run_token, 32):
        raise _OutputOwnershipError('Invalid Merger publication owner token.')
    return image_directory, mask_directory, owner_run_token


def _validate_publication_replacement(paths, record, encoded, side, prior_sides=()):
    # The caller retains every Merger operation lock, so a cooperative owner
    # cannot transfer during these refreshed filesystem checks.  This narrows
    # mutation-boundary races; it is not an atomic defense against a hostile
    # same-user process changing a path after its final check.
    if not _marker_matches_record(paths['marker'], record):
        raise _OutputPublicationError(
            'Merger transaction marker changed before final replacement.')

    for current_side in ('image', 'mask'):
        final_path = paths[f'{current_side}_final']
        directory = _canonical_output_directory(final_path.parent)
        expected_identity = tuple(
            record['targets'][current_side]['directory_identity'])
        if tuple(directory['identity']) != expected_identity:
            raise _OutputPublicationError(
                f'Merger {current_side} output directory identity changed '
                'before final replacement.')

    for prior_side in prior_sides:
        _verify_png_file(paths[f'{prior_side}_final'], encoded[prior_side])

    target = record['targets'][side]
    _verify_png_file(paths[f'{side}_temp'], encoded[side])
    classification = _classify_final(paths[f'{side}_final'], target)
    expected = 'ORIGINAL' if target['original']['exists'] else 'ABSENT'
    if classification != expected:
        raise _OutputPublicationError(
            f'Merger {side} final changed before replacement: '
            f'{classification}.')


def _publish_output_pair_unlocked(
        image_filepath, image, mask_filepath, mask, ownership_spec=None):
    image_filepath = Path(image_filepath)
    mask_filepath = Path(mask_filepath)
    publisher_pid, publisher_creation_ticks = _current_process_identity()
    image_directory, mask_directory, owner_run_token = _publication_directories(
        image_filepath, mask_filepath, ownership_spec)
    image_name = image_filepath.name
    mask_name = mask_filepath.name
    if (_validate_windows_filename(image_name) !=
            _validate_windows_filename(mask_name)):
        raise _OutputPublicationError(
            'Merger image and mask target names must match.')

    token = uuid.uuid4().hex
    image_data, image_new = _encode_image_checked(image_filepath, image)
    mask_data, mask_new = _encode_image_checked(mask_filepath, mask)
    encoded = {'image': image_data, 'mask': mask_data}
    if (image_new['channels'] != 3 or mask_new['channels'] != 1 or
            (image_new['height'], image_new['width']) !=
            (mask_new['height'], mask_new['width'])):
        raise _OutputPublicationError(
            'Merger image and mask dimensions/channels are inconsistent.')

    image_original = _snapshot_original(image_filepath)
    mask_original = _snapshot_original(mask_filepath)
    if image_filepath.exists() and mask_filepath.exists():
        if (_filesystem_identity(image_filepath.stat()) ==
                _filesystem_identity(mask_filepath.stat())):
            raise _OutputPublicationError(
                'Merger image and mask final targets are the same file.')

    record = {
        'version': _MERGER_TXN_WRITE_VERSION,
        'state': 'prepared',
        'token': token,
        'owner_run_token': owner_run_token,
        'publisher_pid': publisher_pid,
        'publisher_creation_ticks': publisher_creation_ticks,
        'targets': {
            'image': {
                'name': image_name,
                'directory_identity': list(image_directory['identity']),
                'original': image_original,
                'new': image_new,
            },
            'mask': {
                'name': mask_name,
                'directory_identity': list(mask_directory['identity']),
                'original': mask_original,
                'new': mask_new,
            },
        },
    }
    paths = _validate_transaction_record(
        record,
        Path(image_directory['path']) / f'{_MERGER_TXN_PREFIX}{token}.json',
        image_directory, mask_directory,
        expected_target_names=(image_name,))
    marker_written = False

    try:
        _write_bytes_checked(paths['image_temp'], image_data, image_new)
        _verify_png_file(paths['image_temp'], image_data)
        _write_bytes_checked(paths['mask_temp'], mask_data, mask_new)
        _verify_png_file(paths['mask_temp'], mask_data)

        if image_original['exists']:
            _copy_file_checked(
                image_filepath, paths['image_backup'], image_original)
        if mask_original['exists']:
            _copy_file_checked(
                mask_filepath, paths['mask_backup'], mask_original)

        if (_snapshot_original(image_filepath) != image_original or
                _snapshot_original(mask_filepath) != mask_original):
            raise _OutputPublicationError(
                'Merger final target changed before transaction preparation.')
        if image_original['exists']:
            _verify_backup(paths, 'image', record['targets']['image'])
        if mask_original['exists']:
            _verify_backup(paths, 'mask', record['targets']['mask'])

        _write_transaction_record(paths['marker'], record, paths)
        marker_written = True

        # Each replacement is atomic for one path only.  The prepared record,
        # verified backups, and attribution-aware recovery protect the logical
        # pair; this is not a two-file atomic operation.
        _validate_publication_replacement(paths, record, encoded, 'image')
        os.replace(paths['image_temp'], image_filepath)
        _verify_png_file(image_filepath, image_data)
        _validate_publication_replacement(
            paths, record, encoded, 'mask', prior_sides=('image',))
        os.replace(paths['mask_temp'], mask_filepath)
        _verify_png_file(mask_filepath, mask_data)
        _verify_png_file(image_filepath, image_data)
        _verify_png_file(mask_filepath, mask_data)

        record['state'] = 'committed'
        _write_transaction_record(
            paths['marker'], record, paths, replace=True)
    except BaseException as exc:
        if marker_written:
            rollback_errors = _rollback_transaction(record, paths)
            if rollback_errors:
                raise _OutputPublicationError(
                    'Merger output publication failed and attribution-aware '
                    'rollback preserved recovery evidence: ' +
                    '; '.join(rollback_errors)) from exc
        else:
            cleanup_errors = _cleanup_transaction(
                paths, record, remove_marker=False)
            if cleanup_errors:
                raise _OutputPublicationError(
                    'Merger output preparation failed and cleanup preserved '
                    'unowned artifacts: ' + '; '.join(cleanup_errors)) from exc
        raise

    cleanup_errors = _cleanup_transaction(paths, record)
    if cleanup_errors:
        io.log_err(
            'Merger output pair was committed, but verified transaction cleanup '
            'was deferred until the next startup: ' + '; '.join(cleanup_errors))
    return _pair_identity_from_committed_record(record)


def _publish_output_pair(image_filepath, image, mask_filepath, mask,
                         ownership_spec=None):
    with _operation_ownership(ownership_spec):
        return _publish_output_pair_unlocked(
            image_filepath, image, mask_filepath, mask,
            ownership_spec=ownership_spec)


def _load_transaction_record(marker):
    try:
        marker_data = _read_unique_regular_bytes(
            marker, 'Merger transaction record')
        record = json.loads(marker_data.decode('utf-8'))
    except _OutputPublicationError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _OutputPublicationError(
            f'Cannot read Merger output recovery record {marker.name}: {exc}') from exc
    if type(record) is not dict:
        raise _OutputPublicationError(
            f'Merger output recovery record is not an object: {marker.name}.')
    return record


def _verify_committed_transaction(record, paths):
    for side in ('image', 'mask'):
        final_path = paths[f'{side}_final']
        expected = record['targets'][side]['new']
        # Recovery has only the saved identity, so verify the PNG shape again.
        data = _read_unique_regular_bytes(final_path, 'Merger PNG target')
        if _new_png_identity(data, final_path.name) != expected:
            raise _OutputPublicationError(
                f'Merger PNG identity mismatch for {final_path.name}.')


def _verify_rolled_back_transaction(record, paths):
    for side in ('image', 'mask'):
        target = record['targets'][side]
        classification = _classify_final(paths[f'{side}_final'], target)
        expected = 'ORIGINAL' if target['original']['exists'] else 'ABSENT'
        if classification != expected:
            raise _OutputPublicationError(
                f'Rolled-back Merger transaction has unexpected {side} '
                f'final content: {classification}.')


def _recover_output_transactions(
        output_path, output_mask_path, expected_target_names=None):
    output_directory = _canonical_output_directory(output_path)
    mask_directory = _canonical_output_directory(output_mask_path)
    output_path = Path(output_directory['path'])
    output_mask_path = Path(mask_directory['path'])
    markers = sorted(output_path.glob(f'{_MERGER_TXN_PREFIX}*.json'))
    for marker in markers:
        record = _load_transaction_record(marker)
        paths = _validate_transaction_record(
            record, marker, output_directory, mask_directory,
            expected_target_names=expected_target_names)
        state = record['state']
        if state == 'prepared':
            errors = _rollback_transaction(record, paths)
            if errors:
                raise _OutputPublicationError(
                    'Unable to recover interrupted Merger output publication: '
                    + '; '.join(errors))
        elif state == 'committed':
            _verify_committed_transaction(record, paths)
            errors = _cleanup_transaction(paths, record)
            if errors:
                raise _OutputPublicationError(
                    'Unable to clean verified committed Merger transaction: '
                    + '; '.join(errors))
        elif state == 'rolled_back':
            _verify_rolled_back_transaction(record, paths)
            errors = _cleanup_transaction(paths, record)
            if errors:
                raise _OutputPublicationError(
                    'Unable to clean verified rolled-back Merger transaction: '
                    + '; '.join(errors))

    orphaned = sorted(
        artifact
        for directory in (output_path, output_mask_path)
        for artifact in directory.glob(f'{_MERGER_ARTIFACT_PREFIX}*'))
    unexpected_markers = sorted(
        marker
        for directory in (output_path, output_mask_path)
        for marker in directory.glob(f'{_MERGER_TXN_PREFIX}*'))
    residue = orphaned + unexpected_markers
    if residue:
        raise _OutputPublicationError(
            'Merger recovery evidence has no valid transaction record; '
            'preserved artifacts: ' +
            ', '.join(artifact.name for artifact in residue))


def _reject_stale_output_pngs(frames, output_path, output_mask_path):
    expected = {
        f'{Path(frame.frame_info.filepath).stem}.png'.casefold()
        for frame in frames
    }
    stale = []
    for label, directory in (
            ('image', Path(output_path)), ('mask', Path(output_mask_path))):
        for filepath in directory.iterdir():
            if (filepath.is_file() and filepath.suffix.casefold() == '.png' and
                    filepath.name.casefold() not in expected):
                stale.append(f'{label}:{filepath.name}')
    if stale:
        raise RuntimeError(
            'stale or unexpected Merger PNG output would make completion '
            'ambiguous; preserved files: ' + ', '.join(sorted(stale)))


MERGER_DEBUG = False
class InteractiveMergerSubprocessor(Subprocessor):

    class Frame(object):
        def __init__(self, prev_temporal_frame_infos=None,
                           frame_info=None,
                           next_temporal_frame_infos=None):
            self.prev_temporal_frame_infos = prev_temporal_frame_infos
            self.frame_info = frame_info
            self.next_temporal_frame_infos = next_temporal_frame_infos
            self.output_filepath = None
            self.output_mask_filepath = None

            self.idx = None
            self.cfg = None
            self.is_done = False
            self.is_processing = False
            self.is_shown = False
            self.image = None
            self.output_pair_identity = None
            self.source_digest = None

    class ProcessingFrame(object):
        def __init__(self, idx=None,
                           cfg=None,
                           prev_temporal_frame_infos=None,
                           frame_info=None,
                           next_temporal_frame_infos=None,
                           output_filepath=None,
                           output_mask_filepath=None,
                           need_return_image=False,
                           track_source=False):
            self.track_source = track_source
            self.source_digest = None
            self.idx = idx
            self.cfg = cfg
            self.prev_temporal_frame_infos = prev_temporal_frame_infos
            self.frame_info = frame_info
            self.next_temporal_frame_infos = next_temporal_frame_infos
            self.output_filepath = output_filepath
            self.output_mask_filepath = output_mask_filepath
            self.output_pair_identity = None

            self.need_return_image = need_return_image
            if self.need_return_image:
                self.image = None

        def read_source(self, filepath):
            # Hash the exact bytes passed to the decoder, without reopening the frame.
            data = Path(filepath).read_bytes()
            self.source_digest = hashlib.sha256(data).digest()
            return data

    class Cli(Subprocessor.Cli):

        def kill(self):
            errors = _shutdown_merger_workers_bounded([self])
            if errors:
                raise _OutputOwnershipError(
                    'Merger worker shutdown failed: ' + '; '.join(errors))

        #override
        def on_initialize(self, client_dict):
            self.log_info ('Running on %s.' % (client_dict['device_name']) )
            self.device_idx  = client_dict['device_idx']
            self.device_name = client_dict['device_name']
            self.predictor_func = client_dict['predictor_func']
            self.predictor_input_shape = client_dict['predictor_input_shape']
            self.face_enhancer_func = client_dict['face_enhancer_func']
            self.xseg_256_extract_func = client_dict['xseg_256_extract_func']
            self.output_ownership_spec = client_dict['output_ownership_spec']


            #transfer and set stdin in order to work code.interact in debug subprocess
            stdin_fd         = client_dict['stdin_fd']
            if stdin_fd is not None:
                sys.stdin = os.fdopen(stdin_fd)

            return None

        #override
        def process_data(self, pf): #pf=ProcessingFrame
            cfg = pf.cfg.copy()

            frame_info = pf.frame_info
            filepath = frame_info.filepath
            loader = pf.read_source if pf.track_source else None

            if len(frame_info.landmarks_list) == 0:
                
                if cfg.mode == 'raw-predict':
                    # Raw prediction skips decoding, but the session still tracks this frame.
                    if loader is not None:
                        loader(filepath)
                    h,w,c = self.predictor_input_shape
                    img_bgr = np.zeros( (h,w,3), dtype=np.uint8)
                    img_mask = np.zeros( (h,w,1), dtype=np.uint8)               
                else:                
                    self.log_info (f'no faces found for {filepath.name}, copying without faces')
                    img_bgr = imagelib.normalize_channels(cv2_imread(filepath, loader_func=loader), 3)
                    h,w,c = img_bgr.shape
                    img_mask = np.zeros( (h,w,1), dtype=img_bgr.dtype)
                    
                pf.output_pair_identity = _publish_output_pair(
                    pf.output_filepath, img_bgr,
                    pf.output_mask_filepath, img_mask,
                    ownership_spec=self.output_ownership_spec)

                if pf.need_return_image:
                    pf.image = np.concatenate ([img_bgr, img_mask], axis=-1)

            else:
                if cfg.type == MergerConfig.TYPE_MASKED:
                    try:
                        final_img = MergeMasked (self.predictor_func, self.predictor_input_shape,
                                                 face_enhancer_func=self.face_enhancer_func,
                                                 xseg_256_extract_func=self.xseg_256_extract_func,
                                                 cfg=cfg,
                                                 frame_info=frame_info,
                                                 loader_func=loader)
                    except Exception as e:
                        e_str = traceback.format_exc()
                        if 'MemoryError' in e_str:
                            raise Subprocessor.SilenceException
                        else:
                            raise Exception( f'Error while merging file [{filepath}]: {e_str}' )

                elif cfg.type == MergerConfig.TYPE_FACE_AVATAR:
                    final_img = MergeFaceAvatar (self.predictor_func, self.predictor_input_shape,
                                                   cfg, pf.prev_temporal_frame_infos,
                                                        pf.frame_info,
                                                        pf.next_temporal_frame_infos )

                pf.output_pair_identity = _publish_output_pair(
                    pf.output_filepath, final_img[...,0:3],
                    pf.output_mask_filepath, final_img[...,3:4],
                    ownership_spec=self.output_ownership_spec)

                if pf.need_return_image:
                    pf.image = final_img

            return pf

        #overridable
        def get_data_name (self, pf):
            #return string identificator of your data
            return pf.frame_info.filepath




    #override
    def __init__(self, is_interactive, merger_session_filepath, predictor_func, predictor_input_shape, face_enhancer_func, xseg_256_extract_func, merger_config, frames, frames_root_path, output_path, output_mask_path, model_iter, subprocess_count=4, owner_run_token=None):
        if len (frames) == 0:
            raise ValueError ("len (frames) == 0")

        super().__init__('Merger', InteractiveMergerSubprocessor.Cli, io_loop_sleep_time=0.001)

        self.is_interactive = is_interactive
        self.merger_session_filepath = Path(merger_session_filepath)
        self.merger_config = merger_config

        self.predictor_func = predictor_func
        self.predictor_input_shape = predictor_input_shape

        self.face_enhancer_func = face_enhancer_func
        self.xseg_256_extract_func = xseg_256_extract_func

        self.frames_root_path = frames_root_path
        self.output_path = output_path
        self.output_mask_path = output_mask_path
        self.model_iter = model_iter
        self._require_output_pair_identity = True

        source = Path(frames_root_path)
        if source.samefile(output_path) or source.samefile(output_mask_path):
            raise _OutputPublicationError(
                'Merger input, image output and mask output must use distinct '
                'directories to avoid overwriting source frames.')

        self._output_ownership = _acquire_output_ownership(
            self.output_path, self.output_mask_path,
            run_token=owner_run_token)
        try:
            ownership_spec = self._output_ownership.worker_spec()
            _validate_output_targets(
                frames, self.output_path, self.output_mask_path,
                ownership_spec)
            with _operation_ownership(ownership_spec):
                _recover_output_transactions(
                    self.output_path, self.output_mask_path,
                    expected_target_names=tuple(
                        f'{Path(frame.frame_info.filepath).stem}.png'
                        for frame in frames))
            _reject_stale_output_pngs(
                frames, self.output_path, self.output_mask_path)
        except BaseException:
            self._output_ownership.close()
            raise

        self.prefetch_frame_count = self.process_count = subprocess_count

        # Host-side worker lifecycle state.  Subprocessor removes workers that
        # report an error, but it has no Merger-specific knowledge of whether
        # required frames remain.  Keep that terminal decision local here.
        self._merger_clients_initialized = False
        self._merger_terminal_failure_reason = None
        self._merger_worker_failure_count = 0
        self._merger_last_worker_failure_reason = None
        self._merger_dead_cli_observations = set()
        self._merger_unresolved_integrity_failures = {}

        session_data = None
        if self.is_interactive and self.merger_session_filepath.exists():
            io.input_skip_pending()
            if io.input_bool ("Use saved session?", True):
                try:
                    with open( str(self.merger_session_filepath), "rb") as f:
                        session_data = pickle.loads(f.read())

                except Exception as e:
                    pass

        self.frames = frames
        self.frames_idxs = list(range(len(frames)))
        self.frames_done_idxs = []
        preferred_current_idx = 0
        reuse_outputs = False
        saved = session_data.get('frames') if isinstance(session_data, dict) else None
        resume = (isinstance(saved, (list, tuple)) and len(saved) == len(frames)
                  and all(frame.frame_info.filepath == old.frame_info.filepath
                          for frame, old in zip(frames, saved)))
        if resume:
            pending = session_data.get('frames_idxs')
            consistent = _saved_session_indexes_are_consistent(
                saved, pending, session_data.get('frames_done_idxs'))
            if consistent:
                preferred_current_idx = pending[0] if pending else len(frames) - 1
            else:
                io.log_info('Saved Merger completion indexes are inconsistent; '
                            'completed frames will be requeued.')

            # Restore settings onto the current inputs, never the saved paths,
            # landmarks, cached previews or worker state.
            io.log_info('Using saved session from ' + '/'.join(self.merger_session_filepath.parts[-2:]))
            reuse_outputs = consistent and self.model_iter == session_data.get('model_iter')
            for frame, old in zip(frames, saved):
                if old.cfg is not None:
                    frame.cfg = old.cfg.__class__(**old.cfg.get_config())

        if frames[0].cfg is None:
            frames[0].cfg = self.merger_config.copy()

        for i, frame in enumerate(self.frames):
            frame.idx = i
            frame.output_filepath      = self.output_path      / ( frame.frame_info.filepath.stem + '.png' )
            frame.output_mask_filepath = self.output_mask_path / ( frame.frame_info.filepath.stem + '.png' )

            if not frame.output_filepath.exists() or not frame.output_mask_filepath.exists():
                frame.is_done = False
                frame.is_shown = False
                frame.output_pair_identity = None
            elif reuse_outputs:
                old = saved[i]
                if old.is_done and _same_frame_inputs(frame, old):
                    frame.is_done = True
                    frame.source_digest = old.source_digest
                    frame.output_pair_identity = getattr(old, 'output_pair_identity', None)

        if resume:
            for frame in self.frames:
                if frame.is_done:
                    identity = getattr(frame, 'output_pair_identity', None)
                    verified, reason = self._verify_frame_completion(
                        frame, identity, record_failure=False)
                    if not verified:
                        io.log_info(
                            f'Saved Merger completion for '
                            f'{frame.frame_info.filepath.name} cannot be '
                            f'verified ({reason}); frame requeued and existing '
                            'outputs preserved.')
                        frame.is_done = False
                        frame.is_shown = False
                        frame.output_pair_identity = None
            self._rebuild_completion_indexes(preferred_current_idx)

    #override
    def process_info_generator(self):
        r = [0] if MERGER_DEBUG else range(self.process_count)

        for i in r:
            worker_name = 'CPU%d' % (i)
            yield worker_name, {'worker_name': worker_name}, {'device_idx': i,
                                      'device_name': 'CPU%d' % (i),
                                      'predictor_func': self.predictor_func,
                                      'predictor_input_shape' : self.predictor_input_shape,
                                      'face_enhancer_func': self.face_enhancer_func,
                                      'xseg_256_extract_func' : self.xseg_256_extract_func,
                                      'output_ownership_spec': self._output_ownership.worker_spec(),
                                      'stdin_fd': sys.stdin.fileno() if MERGER_DEBUG else None
                                      }

    def run(self):
        shutdown_errors = []
        try:
            return super().run()
        finally:
            # Subprocessor.run has no exception-finalizer.  On cancellation or
            # a host-side error, make a bounded attempt to stop every worker.
            # Confirmed exits permit normal ownership release; an unconfirmed
            # process takes the fail-closed quarantine path below.
            try:
                shutdown_errors.extend(_shutdown_merger_workers_bounded(
                    getattr(self, 'clis', ())))
            except Exception as exc:
                shutdown_errors.append(
                    f'bounded worker shutdown failed: {exc}')
            if _shutdown_left_unconfirmed_workers(shutdown_errors):
                # Fail closed.  Keeping the run-lock handles alive prevents a
                # new host from taking ownership while an unconfirmed child may
                # still be using this generation.  The OS releases the handles
                # when this host process exits.
                ownership = getattr(self, '_output_ownership', None)
                if ownership is not None:
                    _QUARANTINED_OUTPUT_OWNERSHIPS.append(ownership)
                    self._output_ownership = None
            else:
                try:
                    self.close_output_ownership()
                except Exception as exc:
                    shutdown_errors.append(
                        f'output ownership release failed: {exc}')
            if shutdown_errors:
                message = ('Merger worker shutdown was not clean: ' +
                           '; '.join(shutdown_errors))
                io.log_err(message)
                raise _OutputOwnershipError(message)

    def close_output_ownership(self):
        ownership = getattr(self, '_output_ownership', None)
        if ownership is not None:
            ownership.close()
            self._output_ownership = None

    def __del__(self):
        try:
            self.close_output_ownership()
        except Exception:
            pass

    #overridable optional
    def on_clients_initialized(self):
        self._merger_clients_initialized = True
        io.progress_bar ("Merging", len(self.frames_idxs)+len(self.frames_done_idxs), initial=len(self.frames_done_idxs) )

        self.process_remain_frames = not self.is_interactive
        self.is_interactive_quitting = not self.is_interactive

        if self.is_interactive:
            help_images = {
                    MergerConfig.TYPE_MASKED :      cv2_imread ( str(Path(__file__).parent / 'gfx' / 'help_merger_masked.jpg') ),
                    MergerConfig.TYPE_FACE_AVATAR : cv2_imread ( str(Path(__file__).parent / 'gfx' / 'help_merger_face_avatar.jpg') ),
                }

            self.main_screen = Screen(initial_scale_to_width=1368, image=None, waiting_icon=True)
            self.help_screen = Screen(initial_scale_to_height=768, image=help_images[self.merger_config.type], waiting_icon=False)
            self.screen_manager = ScreenManager( "Merger", [self.main_screen, self.help_screen], capture_keys=True )
            self.screen_manager.set_current (self.help_screen)
            self.screen_manager.show_current()

            self.masked_keys_funcs = {
                    '`' : lambda cfg,shift_pressed: cfg.set_mode(0),
                    '1' : lambda cfg,shift_pressed: cfg.set_mode(1),
                    '2' : lambda cfg,shift_pressed: cfg.set_mode(2),
                    '3' : lambda cfg,shift_pressed: cfg.set_mode(3),
                    '4' : lambda cfg,shift_pressed: cfg.set_mode(4),
                    '5' : lambda cfg,shift_pressed: cfg.set_mode(5),
                    '6' : lambda cfg,shift_pressed: cfg.set_mode(6),
                    'q' : lambda cfg,shift_pressed: cfg.add_hist_match_threshold(1 if not shift_pressed else 5),
                    'a' : lambda cfg,shift_pressed: cfg.add_hist_match_threshold(-1 if not shift_pressed else -5),
                    'w' : lambda cfg,shift_pressed: cfg.add_erode_mask_modifier(1 if not shift_pressed else 5),
                    's' : lambda cfg,shift_pressed: cfg.add_erode_mask_modifier(-1 if not shift_pressed else -5),
                    'e' : lambda cfg,shift_pressed: cfg.add_blur_mask_modifier(1 if not shift_pressed else 5),
                    'd' : lambda cfg,shift_pressed: cfg.add_blur_mask_modifier(-1 if not shift_pressed else -5),
                    'r' : lambda cfg,shift_pressed: cfg.add_motion_blur_power(1 if not shift_pressed else 5),
                    'f' : lambda cfg,shift_pressed: cfg.add_motion_blur_power(-1 if not shift_pressed else -5),
                    't' : lambda cfg,shift_pressed: cfg.add_super_resolution_power(1 if not shift_pressed else 5),
                    'g' : lambda cfg,shift_pressed: cfg.add_super_resolution_power(-1 if not shift_pressed else -5),
                    'y' : lambda cfg,shift_pressed: cfg.add_blursharpen_amount(1 if not shift_pressed else 5),
                    'h' : lambda cfg,shift_pressed: cfg.add_blursharpen_amount(-1 if not shift_pressed else -5),
                    'u' : lambda cfg,shift_pressed: cfg.add_output_face_scale(1 if not shift_pressed else 5),
                    'j' : lambda cfg,shift_pressed: cfg.add_output_face_scale(-1 if not shift_pressed else -5),
                    'i' : lambda cfg,shift_pressed: cfg.add_image_denoise_power(1 if not shift_pressed else 5),
                    'k' : lambda cfg,shift_pressed: cfg.add_image_denoise_power(-1 if not shift_pressed else -5),
                    'o' : lambda cfg,shift_pressed: cfg.add_bicubic_degrade_power(1 if not shift_pressed else 5),
                    'l' : lambda cfg,shift_pressed: cfg.add_bicubic_degrade_power(-1 if not shift_pressed else -5),
                    'p' : lambda cfg,shift_pressed: cfg.add_color_degrade_power(1 if not shift_pressed else 5),
                    ';' : lambda cfg,shift_pressed: cfg.add_color_degrade_power(-1),
                    ':' : lambda cfg,shift_pressed: cfg.add_color_degrade_power(-5),
                    'z' : lambda cfg,shift_pressed: cfg.toggle_masked_hist_match(),
                    'x' : lambda cfg,shift_pressed: cfg.toggle_mask_mode(),
                    'c' : lambda cfg,shift_pressed: cfg.toggle_color_transfer_mode(),
                    'n' : lambda cfg,shift_pressed: cfg.toggle_sharpen_mode(),
                    }
            self.masked_keys = list(self.masked_keys_funcs.keys())

    #overridable optional
    def on_clients_finalized(self):
        io.progress_bar_close()

        if self.is_interactive:
            self.screen_manager.finalize()

            for frame in self.frames:
                if frame.is_done:
                    verified, reason = self._verify_frame_completion(
                        frame, getattr(frame, 'output_pair_identity', None),
                        record_failure=True)
                    if not verified:
                        io.log_info(
                            f'Merger completion for '
                            f'{frame.frame_info.filepath.name} cannot be saved '
                            f'as complete ({reason}); frame requeued.')
                        frame.is_done = False
                        frame.is_shown = False
                        frame.output_pair_identity = None
            preferred_current_idx = (
                self.frames_idxs[0] if self.frames_idxs else len(self.frames) - 1)
            self._rebuild_completion_indexes(preferred_current_idx)

            for frame in self.frames:
                frame.output_filepath = None
                frame.output_mask_filepath = None
                frame.image = None

            session_data = {
                'frames': self.frames,
                'frames_idxs': self.frames_idxs,
                'frames_done_idxs': self.frames_done_idxs,
                'model_iter' : self.model_iter,
            }
            self.merger_session_filepath.write_bytes( pickle.dumps(session_data) )

            io.log_info ("Session is saved to " + '/'.join (self.merger_session_filepath.parts[-2:]) )

    def _verification_ownership_spec(self):
        ownership = getattr(self, '_output_ownership', None)
        return ownership.worker_spec() if ownership is not None else None

    def _verify_frame_completion(
            self, frame, identity, *, on_verified=None,
            record_failure=False):
        def accept_completion():
            if on_verified is None:
                frame.output_pair_identity = dict(identity)
                frame.is_done = True
            else:
                on_verified()
            self._clear_merger_integrity_failure(frame.idx)

        try:
            with _operation_ownership(self._verification_ownership_spec()):
                verified, reason = _verify_saved_output_pair(
                    identity, frame.output_filepath,
                    frame.output_mask_filepath,
                    on_verified=accept_completion)
                if not verified:
                    frame.is_done = False
                    frame.is_shown = False
                    frame.output_pair_identity = None
                    if record_failure:
                        self._record_merger_integrity_failure(
                            frame.idx, reason)
                return verified, reason
        except _OutputOwnershipError as exc:
            reason = str(exc)
            frame.is_done = False
            frame.is_shown = False
            frame.output_pair_identity = None
            if record_failure:
                self._record_merger_integrity_failure(frame.idx, reason)
            return False, reason

    def _rebuild_completion_indexes(self, preferred_current_idx=None):
        first_incomplete = next(
            (frame.idx for frame in self.frames if not frame.is_done), None)
        if preferred_current_idx is None:
            current_idx = (
                len(self.frames) - 1
                if first_incomplete is None else first_incomplete)
        else:
            current_idx = max(
                0, min(int(preferred_current_idx), len(self.frames) - 1))
            if first_incomplete is not None:
                current_idx = min(current_idx, first_incomplete)
        self.frames_done_idxs = list(range(current_idx))
        self.frames_idxs = list(range(current_idx, len(self.frames)))

    def _get_merger_frame_counts(self):
        total_count = len(self.frames)
        completed_count = sum(1 for frame in self.frames if frame.is_done)
        return completed_count, total_count - completed_count, total_count

    def _record_merger_worker_failure(self, reason):
        self._merger_worker_failure_count += 1
        self._merger_last_worker_failure_reason = reason

    def _record_merger_integrity_failure(self, frame_idx, reason):
        failures = getattr(
            self, '_merger_unresolved_integrity_failures', None)
        if failures is None:
            failures = {}
            self._merger_unresolved_integrity_failures = failures
        failures[frame_idx] = reason

    def _clear_merger_integrity_failure(self, frame_idx):
        failures = getattr(
            self, '_merger_unresolved_integrity_failures', None)
        if failures is not None:
            failures.pop(frame_idx, None)

    def _reap_unexpectedly_dead_clients(self):
        """Return work owned by children that exited without a queue error.

        The first dead observation is deferred for one host-loop iteration.
        This gives Subprocessor's normal queue drain another chance to consume
        an error/success message that was flushed as the child exited.  A child
        still present and dead on the next observation has no usable callback,
        so its in-flight frame is returned exactly once here.
        """
        if not self._merger_clients_initialized:
            return

        observed = self._merger_dead_cli_observations
        live_cli_ids = {id(cli) for cli in self.clis}
        observed.intersection_update(live_cli_ids)

        for cli in self.clis[:]:
            if cli.p.is_alive():
                observed.discard(id(cli))
                continue

            cli_id = id(cli)
            if cli_id not in observed:
                observed.add(cli_id)
                continue

            exit_code = cli.p.exitcode
            worker_name = cli.host_dict.get('worker_name', cli.name)
            reason = (f"Merger worker {worker_name} exited without a status "
                      f"message (exit code {exit_code}).")

            if cli.state == 1 and cli.sent_data is not None:
                cli.host_dict['_merger_worker_failure_reason'] = reason
                sent_data = cli.sent_data
                cli.sent_data = None
                self.on_data_return(cli.host_dict, sent_data)
            else:
                self._record_merger_worker_failure(reason)

            cli.p.join()
            observed.discard(cli_id)
            if cli in self.clis:
                self.clis.remove(cli)

    def _check_merger_terminal_worker_failure(self):
        if not self._merger_clients_initialized or len(self.clis) != 0:
            return False

        completed_count, remaining_count, total_count = self._get_merger_frame_counts()
        if remaining_count == 0:
            return False

        if self._merger_terminal_failure_reason is None:
            reason = ("No viable Merger workers remain: "
                      f"{completed_count}/{total_count} frames completed; "
                      f"{remaining_count} remain unfinished.")
            if self._merger_last_worker_failure_reason is not None:
                reason += " Last worker failure: " + self._merger_last_worker_failure_reason
            self._merger_terminal_failure_reason = reason
            io.log_err(reason)
        return True

    #override
    def on_tick(self):
        io.process_messages()

        self._reap_unexpectedly_dead_clients()
        if self._check_merger_terminal_worker_failure():
            return True

        go_prev_frame = False
        go_first_frame = False
        go_prev_frame_overriding_cfg = False
        go_first_frame_overriding_cfg = False

        go_next_frame = self.process_remain_frames
        go_next_frame_overriding_cfg = False
        go_last_frame_overriding_cfg = False

        cur_frame = None
        if len(self.frames_idxs) != 0:
            cur_frame = self.frames[self.frames_idxs[0]]

        if self.is_interactive:

            screen_image = None if self.process_remain_frames else \
                                   self.main_screen.get_image()

            self.main_screen.set_waiting_icon( self.process_remain_frames or \
                                               self.is_interactive_quitting )

            if cur_frame is not None and not self.is_interactive_quitting:

                if not self.process_remain_frames:
                    if cur_frame.is_done:
                        if not cur_frame.is_shown:
                            if cur_frame.image is None:
                                image      = cv2_imread (cur_frame.output_filepath, verbose=False)
                                image_mask = cv2_imread (cur_frame.output_mask_filepath, verbose=False)
                                if image is None or image_mask is None:
                                    # unable to read? recompute then
                                    cur_frame.is_done = False
                                    cur_frame.output_pair_identity = None
                                else:
                                    image = imagelib.normalize_channels(image, 3)
                                    image_mask = imagelib.normalize_channels(image_mask, 1)
                                    cur_frame.image = np.concatenate([image, image_mask], -1)

                            if cur_frame.is_done:
                                io.log_info (cur_frame.cfg.to_string( cur_frame.frame_info.filepath.name) )
                                cur_frame.is_shown = True
                                screen_image = cur_frame.image
                    else:
                        self.main_screen.set_waiting_icon(True)

            self.main_screen.set_image(screen_image)
            self.screen_manager.show_current()

            key_events = self.screen_manager.get_key_events()
            key, chr_key, ctrl_pressed, alt_pressed, shift_pressed = key_events[-1] if len(key_events) > 0 else (0,0,False,False,False)

            if key == 9: #tab
                self.screen_manager.switch_screens()
            else:
                if key == 27: #esc
                    self.is_interactive_quitting = True
                elif self.screen_manager.get_current() is self.main_screen:

                    if self.merger_config.type == MergerConfig.TYPE_MASKED and chr_key in self.masked_keys:
                        self.process_remain_frames = False

                        if cur_frame is not None:
                            cfg = cur_frame.cfg
                            prev_cfg = cfg.copy()

                            if cfg.type == MergerConfig.TYPE_MASKED:
                                self.masked_keys_funcs[chr_key](cfg, shift_pressed)

                            if prev_cfg != cfg:
                                io.log_info ( cfg.to_string(cur_frame.frame_info.filepath.name) )
                                cur_frame.is_done = False
                                cur_frame.is_shown = False
                                cur_frame.output_pair_identity = None
                    else:

                        if chr_key == ',' or chr_key == 'm':
                            self.process_remain_frames = False
                            go_prev_frame = True

                            if chr_key == ',':
                                if shift_pressed:
                                    go_first_frame = True

                            elif chr_key == 'm':
                                if not shift_pressed:
                                    go_prev_frame_overriding_cfg = True
                                else:
                                    go_first_frame_overriding_cfg = True

                        elif chr_key == '.' or chr_key == '/':
                            self.process_remain_frames = False
                            go_next_frame = True

                            if chr_key == '.':
                                if shift_pressed:
                                    self.process_remain_frames = not self.process_remain_frames

                            elif chr_key == '/':
                                if not shift_pressed:
                                    go_next_frame_overriding_cfg = True
                                else:
                                    go_last_frame_overriding_cfg = True

                        elif chr_key == '-':
                            self.screen_manager.get_current().diff_scale(-0.1)
                        elif chr_key == '=':
                            self.screen_manager.get_current().diff_scale(0.1)
                        elif chr_key == 'v':
                            self.screen_manager.get_current().toggle_show_checker_board()

        if go_prev_frame:
            if cur_frame is None or cur_frame.is_done:
                if cur_frame is not None:
                    cur_frame.image = None

                while True:
                    if len(self.frames_done_idxs) > 0:
                        prev_frame = self.frames[self.frames_done_idxs.pop()]
                        self.frames_idxs.insert(0, prev_frame.idx)
                        prev_frame.is_shown = False
                        io.progress_bar_inc(-1)

                        if cur_frame is not None and (go_prev_frame_overriding_cfg or go_first_frame_overriding_cfg):
                            if prev_frame.cfg != cur_frame.cfg:
                                prev_frame.cfg = cur_frame.cfg.copy()
                                prev_frame.is_done = False
                                prev_frame.output_pair_identity = None

                        cur_frame = prev_frame

                    if go_first_frame_overriding_cfg or go_first_frame:
                        if len(self.frames_done_idxs) > 0:
                            continue
                    break

        elif go_next_frame:
            if cur_frame is not None and cur_frame.is_done:
                cur_frame.image = None
                cur_frame.is_shown = True
                self.frames_done_idxs.append(cur_frame.idx)
                self.frames_idxs.pop(0)
                io.progress_bar_inc(1)

                f = self.frames

                if len(self.frames_idxs) != 0:
                    next_frame = f[ self.frames_idxs[0] ]
                    next_frame.is_shown = False

                    if go_next_frame_overriding_cfg or go_last_frame_overriding_cfg:

                        if go_next_frame_overriding_cfg:
                            to_frames = next_frame.idx+1
                        else:
                            to_frames = len(f)

                        for i in range( next_frame.idx, to_frames ):
                            f[i].cfg = None

                    for i in range( min(len(self.frames_idxs), self.prefetch_frame_count) ):
                        frame = f[ self.frames_idxs[i] ]
                        if frame.cfg is None:
                            if i == 0:
                                frame.cfg = cur_frame.cfg.copy()
                            else:
                                frame.cfg = f[ self.frames_idxs[i-1] ].cfg.copy()

                            frame.is_done = False #initiate solve again
                            frame.is_shown = False
                            frame.output_pair_identity = None

            if len(self.frames_idxs) == 0:
                self.process_remain_frames = False

        return (self.is_interactive and self.is_interactive_quitting) or \
               (not self.is_interactive and self.process_remain_frames == False)


    #override
    def on_data_return (self, host_dict, pf):
        worker_name = host_dict.get('worker_name', 'unknown')
        reason = host_dict.pop('_merger_worker_failure_reason', None)
        if reason is None:
            frame_name = pf.frame_info.filepath.name if pf is not None else 'unknown frame'
            reason = f"Merger worker {worker_name} failed while processing {frame_name}."
        self._record_merger_worker_failure(reason)

        if pf is None:
            return
        frame = self.frames[pf.idx]
        frame.is_done = False
        frame.is_processing = False
        frame.output_pair_identity = None

    #override
    def on_result (self, host_dict, pf_sent, pf_result):
        frame = self.frames[pf_result.idx]
        frame.is_processing = False
        if frame.cfg == pf_result.cfg:
            if getattr(self, '_require_output_pair_identity', False):
                identity = getattr(pf_result, 'output_pair_identity', None)
                def accept_completion():
                    frame.output_pair_identity = dict(identity)
                    frame.source_digest = pf_result.source_digest
                    self._clear_merger_integrity_failure(frame.idx)
                    frame.is_done = True
                    frame.image = pf_result.image

                verified, reason = self._verify_frame_completion(
                    frame, identity, on_verified=accept_completion,
                    record_failure=True)
                if not verified:
                    io.log_err(
                        f'Merger worker result for '
                        f'{frame.frame_info.filepath.name} lacks a verified '
                        f'output pair ({reason}); frame requeued.')
                    return
            else:
                frame.is_done = True
                frame.image = pf_result.image

    #override
    def get_data(self, host_dict):
        if self.is_interactive and self.is_interactive_quitting:
            return None

        for i in range ( min(len(self.frames_idxs), self.prefetch_frame_count) ):
            frame = self.frames[ self.frames_idxs[i] ]

            if not frame.is_done and not frame.is_processing and frame.cfg is not None:
                frame.is_processing = True
                return InteractiveMergerSubprocessor.ProcessingFrame(idx=frame.idx,
                                                           cfg=frame.cfg.copy(),
                                                           prev_temporal_frame_infos=frame.prev_temporal_frame_infos,
                                                           frame_info=frame.frame_info,
                                                           next_temporal_frame_infos=frame.next_temporal_frame_infos,
                                                           output_filepath=frame.output_filepath,
                                                           output_mask_filepath=frame.output_mask_filepath,
                                                           need_return_image=True,
                                                           track_source=self.is_interactive)

        return None

    #override
    def get_result(self):
        if (self._merger_terminal_failure_reason is not None or
                bool(getattr(
                    self, '_merger_unresolved_integrity_failures', None)) or
                any(frame.is_processing for frame in self.frames)):
            return 1
        if self.is_interactive:
            # Merger.main retains the historical pause mapping based on
            # frames_idxs.  Normalize the terminal all-complete state from the
            # authoritative frame flags so a navigation cursor cannot turn a
            # completed interactive run into status 2.
            if self.frames and all(frame.is_done for frame in self.frames):
                self.frames_done_idxs = list(range(len(self.frames)))
                self.frames_idxs = []
            return 0
        if not self.frames or any(not frame.is_done for frame in self.frames):
            return 1
        if not getattr(self, '_require_output_pair_identity', False):
            return 0

        for frame in self.frames:
            identity = getattr(frame, 'output_pair_identity', None)

            def accept_completion(frame=frame, identity=identity):
                frame.output_pair_identity = dict(identity)
                self._clear_merger_integrity_failure(frame.idx)
                frame.is_done = True

            verified, _reason = self._verify_frame_completion(
                frame, identity, on_verified=accept_completion,
                record_failure=True)
            if not verified:
                return 1

        return 0
