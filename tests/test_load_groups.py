"""Load a small groups file with and without a catalogue."""

from types import SimpleNamespace

import h5py
import pytest

from velociraptor.particles import load_groups


@pytest.fixture
def group_file(tmp_path):
    path = tmp_path / "sample.catalog_groups"
    with h5py.File(path, "w") as handle:
        handle["File_id"] = [0]
        handle["Num_of_files"] = [1]
        handle["Num_of_groups"] = [1]
        handle["Total_num_of_groups"] = [1]
        handle["Group_Size"] = [3]
        handle["Offset"] = [0]
        handle["Offset_unbound"] = [0]
    return path


def test_load_groups_without_catalogue(group_file):
    groups = load_groups(group_file)
    assert groups.catalogue is None
    assert groups.group_size.tolist() == [3]

    for suffix, ids in [("", [11, 12]), (".unbound", [13])]:
        for kind, key, values in [
            ("particles", "Particle_IDs", ids),
            ("parttypes", "Particle_types", [1] * len(ids)),
        ]:
            path = group_file.with_name(f"sample.catalog_{kind}{suffix}")
            with h5py.File(path, "w") as handle:
                handle["File_id"] = [0]
                handle["Num_of_files"] = [1]
                handle["Num_of_particles_in_groups"] = [len(ids)]
                handle["Total_num_of_particles_in_all_groups"] = [len(ids)]
                handle[key] = values

    bound, unbound = groups.extract_halo(0)
    assert bound.particle_ids.tolist() == [11, 12]
    assert unbound.particle_ids.tolist() == [13]


def test_load_groups_with_catalogue(group_file):
    catalogue = SimpleNamespace(mask=Ellipsis)
    assert load_groups(group_file, catalogue).catalogue is catalogue


def test_load_groups_rejects_masked_catalogue(group_file):
    with pytest.raises(ValueError, match="masked catalogue"):
        load_groups(group_file, SimpleNamespace(mask=[0]))
