"""Local-folder stand-in for the future custom file-server connector.

This is the only module that fetches source bytes. Callers provide an
already-scoped client folder; this reader never discovers or selects clients.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from pathlib import Path


class SourceReadError(RuntimeError):
    """A scoped source folder or one of its files cannot be read safely."""


def refuse_symlinks(folder: Path) -> None:
    """Raise unless ``folder`` is a real directory with no symlink at any depth.

    The knowledge build reads a client's documents folder by path, so a symlink
    in it could pull in a file from outside that client's folder.
    """

    if folder.is_symlink():
        raise SourceReadError("The documents folder must not be a symlink")
    if not folder.is_dir():
        raise SourceReadError("The documents folder cannot be opened")
    for entry in folder.rglob("*"):
        if entry.is_symlink():
            raise SourceReadError(
                f"Documents entry is a symlink: {entry.relative_to(folder)}"
            )


def read_local_folder(folder: Path) -> Iterator[tuple[str, bytes]]:
    """Yield ``(relative filename, bytes)`` for a flat, non-symlinked folder.

    O_NOFOLLOW and descriptor-relative opens prevent a symlink from being used
    to escape the already-scoped folder. Non-regular entries are rejected.
    """

    if folder.is_symlink():
        raise SourceReadError("The source folder must not be a symlink")

    no_follow = getattr(os, "O_NOFOLLOW", 0)
    directory = getattr(os, "O_DIRECTORY", 0)
    root_fd: int | None = None
    try:
        try:
            root_fd = os.open(folder, os.O_RDONLY | no_follow | directory)
        except OSError as exc:
            raise SourceReadError("The source folder cannot be opened") from exc

        if not stat.S_ISDIR(os.fstat(root_fd).st_mode):
            raise SourceReadError("The source path must be a directory")

        try:
            with os.scandir(root_fd) as entries:
                ordered_entries = sorted(entries, key=lambda entry: entry.name)
        except OSError as exc:
            raise SourceReadError("The source folder cannot be listed") from exc

        for entry in ordered_entries:
            if entry.is_symlink():
                raise SourceReadError(
                    f"Source entry is a symlink: {entry.name}"
                )
            try:
                mode = entry.stat(follow_symlinks=False).st_mode
            except OSError as exc:
                raise SourceReadError(
                    f"Source entry cannot be inspected: {entry.name}"
                ) from exc
            if not stat.S_ISREG(mode):
                raise SourceReadError(
                    f"Source entry is not a regular file: {entry.name}"
                )

            file_fd: int | None = None
            try:
                file_fd = os.open(
                    entry.name, os.O_RDONLY | no_follow, dir_fd=root_fd
                )
                if not stat.S_ISREG(os.fstat(file_fd).st_mode):
                    raise SourceReadError(
                        f"Source entry is not a regular file: {entry.name}"
                    )
                with os.fdopen(file_fd, "rb", closefd=True) as source_file:
                    file_fd = None
                    yield entry.name, source_file.read()
            except SourceReadError:
                raise
            except OSError as exc:
                raise SourceReadError(
                    f"Source file cannot be read: {entry.name}"
                ) from exc
            finally:
                if file_fd is not None:
                    os.close(file_fd)
    finally:
        if root_fd is not None:
            os.close(root_fd)
