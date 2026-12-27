"""
Tests the observational data loading / writing.
"""

from velociraptor.observations import (
    load_observations,
    ObservationalData,
    MultiRedshiftObservationalData,
)

import unyt
import os
import pytest

from astropy.cosmology import FlatLambdaCDM
from matplotlib.figure import Figure

sample_cosmology = FlatLambdaCDM(H0=70, Om0=0.3, Ob0=0.048, name="test", m_nu=0.0)


def test_single_obs():
    """
    Tests that writing and reading a single observation works.
    """

    test_obs = ObservationalData()

    test_obs.associate_x(
        unyt.unyt_array([1, 2, 3], "Solar_Mass"),
        scatter=None,
        comoving=False,
        description="Galaxy Stellar Mass",
    )
    test_obs.associate_y(
        unyt.unyt_array([1, 2, 3], "kpc"),
        scatter=None,
        comoving=False,
        description="Galaxy Half-Mass Radius",
    )
    test_obs.associate_citation("Test et al. 2020", "Test001")
    test_obs.associate_name("Test Single Obs")
    test_obs.associate_comment("No Comment")
    test_obs.associate_redshift(0.1, redshift_lower=0.0, redshift_upper=0.2)
    test_obs.associate_plot_as("points")
    test_obs.associate_cosmology(sample_cosmology)

    if os.path.exists("test.hdf5"):
        os.remove("test.hdf5")
    test_obs.write("test.hdf5")

    comparison_obs = ObservationalData()
    comparison_obs.load("test.hdf5")

    assert comparison_obs.citation == test_obs.citation
    assert comparison_obs.bibcode == test_obs.bibcode
    assert comparison_obs.comment == test_obs.comment
    assert comparison_obs.redshift == test_obs.redshift
    assert comparison_obs.plot_as == test_obs.plot_as
    assert str(comparison_obs.cosmology) == str(test_obs.cosmology)
    assert (comparison_obs.x == test_obs.x).all()
    assert (comparison_obs.y == test_obs.y).all()

    os.remove("test.hdf5")


def test_multi_obs():
    """
    Tests that writing and reading a single observation works.
    """

    if os.path.exists("multi_z_test.hdf5"):
        os.remove("multi_z_test.hdf5")

    multi_z = MultiRedshiftObservationalData()
    multi_z.associate_citation("Test et al. 2020", "Test001")
    multi_z.associate_name("Test Single Obs")
    multi_z.associate_comment("No Comment")
    multi_z.associate_cosmology(sample_cosmology)

    for repeat, redshift in enumerate([0.5, 1.0, 1.5], start=1):
        # Repeat tests how we handle multiple lengths in the
        # data file.
        test_obs = ObservationalData()

        test_obs.associate_x(
            unyt.unyt_array([1, 2, 3] * repeat, "Solar_Mass"),
            scatter=None,
            comoving=False,
            description="Galaxy Stellar Mass",
        )
        test_obs.associate_y(
            unyt.unyt_array([1, 2, 3] * repeat, "kpc"),
            scatter=unyt.unyt_array([[1, 1], [1, 1], [1, 1]] * repeat, "kpc"),
            comoving=False,
            description="Galaxy Half-Mass Radius",
        )

        test_obs.associate_plot_as("points")
        test_obs.associate_redshift(
            redshift, redshift_lower=redshift - 0.25, redshift_upper=redshift + 0.25
        )

        multi_z.associate_dataset(test_obs)

    multi_z.write("multi_z_test.hdf5")

    # Now, can we read it?

    new_multi_z = MultiRedshiftObservationalData()
    new_multi_z.load("multi_z_test.hdf5")

    assert new_multi_z.citation == multi_z.citation
    assert new_multi_z.bibcode == multi_z.bibcode
    assert new_multi_z.comment == multi_z.comment
    assert new_multi_z.name == multi_z.name
    assert new_multi_z.code_version == multi_z.code_version

    for new, old in zip(new_multi_z.datasets, multi_z.datasets):
        assert new.citation == old.citation
        assert new.bibcode == old.bibcode
        assert new.comment == old.comment
        assert new.redshift == old.redshift
        assert new.plot_as == old.plot_as
        assert str(new.cosmology) == str(old.cosmology)
        assert (new.x == old.x).all()
        assert (new.y == old.y).all()

    # In the read version, test the overlaps.

    assert new_multi_z.get_datasets_overlapping_with([0.4, 0.6])[0].redshift == 0.5

    os.remove("multi_z_test.hdf5")


def create_single_point_obs(**y_kwargs):
    """
    Creates an observation with one data point, given as scalars. This is what
    you get from e.g. a table with only one row.
    """

    test_obs = ObservationalData()

    test_obs.associate_x(
        unyt.unyt_quantity(1.0, "Solar_Mass"),
        scatter=None,
        comoving=False,
        description="Galaxy Stellar Mass",
    )
    test_obs.associate_y(
        unyt.unyt_quantity(3.0, "kpc"),
        comoving=False,
        description="Galaxy Half-Mass Radius",
        **y_kwargs,
    )
    test_obs.associate_citation("Test et al. 2020", "Test001")
    test_obs.associate_name("Test Single Point")
    test_obs.associate_comment("No Comment")
    test_obs.associate_redshift(0.1, redshift_lower=0.0, redshift_upper=0.2)
    test_obs.associate_plot_as("points")
    test_obs.associate_cosmology(sample_cosmology)

    return test_obs


def plotted_error_bar(obs):
    """
    Plots a single data point, and returns the ends of its vertical error bar.
    """

    ax = Figure().subplots()
    obs.plot_on_axes(ax)
    _, _, (error_bar,) = ax.containers[0]

    return error_bar.get_segments()[0][:, 1].tolist()


@pytest.mark.parametrize(
    "y_kwargs, expected_error_bar",
    [
        (dict(scatter=unyt.unyt_quantity(1.0, "kpc")), [2.0, 4.0]),
        # Separate lower and upper scatter
        (dict(scatter=unyt.unyt_array([1.0, 2.0], "kpc")), [2.0, 5.0]),
        # By default, limits have a scatter of a third of the value
        (
            dict(
                scatter=None,
                lolims=unyt.unyt_array(True, "dimensionless"),
                uplims=unyt.unyt_array(False, "dimensionless"),
            ),
            [3.0, 4.0],
        ),
    ],
    ids=["symmetric_scatter", "lower_and_upper_scatter", "limits"],
)
def test_single_point_obs(y_kwargs, expected_error_bar, tmp_path):
    """
    Tests that a single data point can be written, read, and plotted.
    """

    test_obs = create_single_point_obs(**y_kwargs)
    test_obs.write(tmp_path / "test.hdf5")
    (loaded_obs,) = load_observations(tmp_path / "test.hdf5")

    for obs in [test_obs, loaded_obs]:
        assert plotted_error_bar(obs) == expected_error_bar
        assert obs.x.tolist() == [1.0]
        assert obs.y.tolist() == [3.0]


def test_load_scalar_obs(tmp_path):
    """
    Tests that a single data point can be read from files that contain scalars,
    as they were written by previous versions.
    """

    test_obs = create_single_point_obs(scatter=None)
    test_obs.x = unyt.unyt_quantity(1.0, "Solar_Mass")
    test_obs.y = unyt.unyt_quantity(3.0, "kpc")
    test_obs.y_scatter = unyt.unyt_array([1.0, 2.0], "kpc")
    test_obs.upper_limits = unyt.unyt_array(False, "dimensionless")
    test_obs.write(tmp_path / "test.hdf5")
    (loaded_obs,) = load_observations(tmp_path / "test.hdf5")

    assert plotted_error_bar(loaded_obs) == [2.0, 5.0]
    assert loaded_obs.x.tolist() == [1.0]
    assert loaded_obs.y.tolist() == [3.0]
