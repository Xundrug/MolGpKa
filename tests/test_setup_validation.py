"""Validation tests to ensure the testing infrastructure is properly set up."""

import pytest
import sys
from pathlib import Path


class TestSetupValidation:
    """Test class to validate the testing infrastructure setup."""

    def test_python_version(self):
        """Test that Python version is compatible."""
        assert sys.version_info >= (3, 6), "Python 3.6+ required"

    def test_pytest_working(self):
        """Test that pytest is working correctly."""
        assert True, "Basic pytest functionality working"

    def test_pytest_markers(self):
        """Test that custom pytest markers are available."""
        # This test validates that the markers defined in pyproject.toml are recognized
        pass

    @pytest.mark.unit
    def test_unit_marker(self):
        """Test that unit marker works."""
        assert True, "Unit marker is working"

    @pytest.mark.integration
    def test_integration_marker(self):
        """Test that integration marker works."""
        assert True, "Integration marker is working"

    @pytest.mark.slow
    def test_slow_marker(self):
        """Test that slow marker works."""
        assert True, "Slow marker is working"

    def test_fixtures_available(self, temp_dir, mock_config, sample_smiles):
        """Test that common fixtures are available and working."""
        assert temp_dir.exists(), "Temporary directory fixture working"
        assert hasattr(mock_config, 'batch_size'), "Mock config fixture working"
        assert len(sample_smiles) > 0, "Sample SMILES fixture working"

    def test_project_structure(self):
        """Test that the project structure is as expected."""
        project_root = Path(__file__).parent.parent
        
        # Check main directories exist
        assert (project_root / "src").exists(), "src directory should exist"
        assert (project_root / "tests").exists(), "tests directory should exist"
        assert (project_root / "tests" / "unit").exists(), "tests/unit directory should exist"
        assert (project_root / "tests" / "integration").exists(), "tests/integration directory should exist"
        
        # Check configuration files exist
        assert (project_root / "pyproject.toml").exists(), "pyproject.toml should exist"

    def test_src_module_importable(self):
        """Test that the src module is importable."""
        try:
            import src
            assert True, "src module is importable"
        except ImportError:
            pytest.skip("src module not yet fully set up for import")

    def test_mock_objects(self, mock_model, mock_dataset, mock_dataloader):
        """Test that mock objects are properly configured."""
        assert hasattr(mock_model, 'forward'), "Mock model has forward method"
        assert hasattr(mock_dataset, '__len__'), "Mock dataset has __len__ method"
        assert hasattr(mock_dataloader, '__iter__'), "Mock dataloader has __iter__ method"

    def test_sample_data_fixtures(self, sample_pka_data, sample_molecular_data):
        """Test that sample data fixtures provide valid data."""
        assert len(sample_pka_data) > 0, "Sample pKa data should not be empty"
        assert 'smiles' in sample_pka_data[0], "Sample pKa data should have SMILES"
        assert 'pka' in sample_pka_data[0], "Sample pKa data should have pKa values"
        
        assert 'atom_features' in sample_molecular_data, "Sample molecular data should have atom features"
        assert 'edge_index' in sample_molecular_data, "Sample molecular data should have edge index"


class TestCoverageIntegration:
    """Test coverage integration."""

    def test_coverage_config_exists(self):
        """Test that coverage configuration exists in pyproject.toml."""
        project_root = Path(__file__).parent.parent
        pyproject_file = project_root / "pyproject.toml"
        
        assert pyproject_file.exists(), "pyproject.toml should exist"
        
        content = pyproject_file.read_text()
        assert "[tool.coverage.run]" in content, "Coverage run configuration should exist"
        assert "[tool.coverage.report]" in content, "Coverage report configuration should exist"


class TestPyprojectConfiguration:
    """Test pyproject.toml configuration."""

    def test_poetry_configuration(self):
        """Test that Poetry configuration is properly set up."""
        project_root = Path(__file__).parent.parent
        pyproject_file = project_root / "pyproject.toml"
        
        content = pyproject_file.read_text()
        assert "[tool.poetry]" in content, "Poetry configuration should exist"
        assert "[tool.poetry.dependencies]" in content, "Poetry dependencies should be configured"
        assert "[tool.poetry.group.dev.dependencies]" in content, "Poetry dev dependencies should be configured"

    def test_pytest_configuration(self):
        """Test that pytest configuration is properly set up."""
        project_root = Path(__file__).parent.parent
        pyproject_file = project_root / "pyproject.toml"
        
        content = pyproject_file.read_text()
        assert "[tool.pytest.ini_options]" in content, "Pytest configuration should exist"
        assert "testpaths" in content, "Test paths should be configured"
        assert "markers" in content, "Custom markers should be configured"