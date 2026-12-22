from concurrent.futures import ThreadPoolExecutor
from pathlib import PureWindowsPath
from zipfile import ZipFile

import pytest

from training.prefetch_photometric_portraits import cache_member, comparable_path


def test_parallel_publication_keeps_exact_bytes_and_existing_cache(tmp_path):
    archive_path = tmp_path / 'fixture.zip'
    payload = b'fixture portrait bytes' * 1000
    with ZipFile(archive_path, 'w') as archive:
        archive.writestr('images/train/example.jpg', payload)
    root = tmp_path / 'data'

    def publish(_):
        with ZipFile(archive_path) as archive:
            return cache_member(archive, 'images/train/example.jpg', root)

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(publish, range(8)))
    path = root / 'images/train/example.jpg'
    assert path.read_bytes() == payload and list(path.parent.iterdir()) == [path]
    assert publish(0) is False
    path.write_bytes(b'preserve this different file')
    with pytest.raises(ValueError, match='differs'):
        publish(0)
    assert path.read_bytes() == b'preserve this different file'


def test_prefetch_rejects_escape_before_reading_archive(tmp_path):
    with pytest.raises(ValueError, match='cache path'):
        cache_member(None, '../outside.jpg', tmp_path)


@pytest.mark.parametrize(('root', 'child', 'outside'), [
    ('D:/portraits', r'\\?\D:\portraits\images\a.jpg', r'\\?\D:\elsewhere\a.jpg'),
    (r'\\server\share\portraits', r'\\?\UNC\server\share\portraits\a.jpg',
     r'\\?\UNC\server\other\portraits\a.jpg'),
])
def test_extended_windows_prefix_does_not_change_resolved_containment(root, child, outside):
    base = comparable_path(PureWindowsPath(root))
    assert comparable_path(PureWindowsPath(child)).is_relative_to(base)
    assert not comparable_path(PureWindowsPath(outside)).is_relative_to(base)
    assert not comparable_path(PureWindowsPath(r'\\?\GLOBALROOT\Device\a.jpg')).is_relative_to(base)
