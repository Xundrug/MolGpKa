import os
import tempfile
import pytest
from pathlib import Path
from unittest.mock import Mock, MagicMock


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def temp_file():
    """Create a temporary file for tests."""
    with tempfile.NamedTemporaryFile(mode='w+', delete=False) as f:
        yield Path(f.name)
    os.unlink(f.name)


@pytest.fixture
def mock_config():
    """Mock configuration object for testing."""
    config = Mock()
    config.batch_size = 32
    config.learning_rate = 0.001
    config.epochs = 100
    config.device = 'cpu'
    config.model_type = 'gcn'
    return config


@pytest.fixture
def sample_smiles():
    """Sample SMILES strings for testing."""
    return [
        'CCO',  # ethanol
        'CC(C)O',  # isopropanol
        'c1ccccc1',  # benzene
        'CCN(CC)CC',  # triethylamine
        'CC(=O)O',  # acetic acid
    ]


@pytest.fixture
def sample_pka_data():
    """Sample pKa data for testing."""
    return [
        {'smiles': 'CCO', 'pka': 15.9, 'type': 'acid'},
        {'smiles': 'CC(C)O', 'pka': 17.1, 'type': 'acid'},
        {'smiles': 'CCN(CC)CC', 'pka': 10.75, 'type': 'base'},
        {'smiles': 'CC(=O)O', 'pka': 4.76, 'type': 'acid'},
    ]


@pytest.fixture
def mock_model():
    """Mock model for testing."""
    model = MagicMock()
    model.forward.return_value = Mock()
    model.eval.return_value = model
    model.train.return_value = model
    model.parameters.return_value = []
    return model


@pytest.fixture
def mock_dataset():
    """Mock dataset for testing."""
    dataset = Mock()
    dataset.__len__ = Mock(return_value=100)
    dataset.__getitem__ = Mock(return_value={'x': Mock(), 'edge_index': Mock(), 'y': Mock()})
    return dataset


@pytest.fixture
def mock_dataloader():
    """Mock DataLoader for testing."""
    dataloader = Mock()
    dataloader.__iter__ = Mock(return_value=iter([Mock() for _ in range(10)]))
    dataloader.__len__ = Mock(return_value=10)
    return dataloader


@pytest.fixture
def sample_molecular_data():
    """Sample molecular data structures for testing."""
    return {
        'atom_features': [[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 1]],
        'bond_features': [[1, 0], [0, 1], [1, 1]],
        'edge_index': [[0, 1, 2], [1, 2, 0]],
        'num_atoms': 3,
        'num_bonds': 3,
    }


@pytest.fixture(scope='session')
def test_data_dir():
    """Directory containing test data files."""
    return Path(__file__).parent / 'data'


@pytest.fixture
def mock_rdkit_mol():
    """Mock RDKit Mol object for testing."""
    mol = Mock()
    mol.GetNumAtoms.return_value = 5
    mol.GetNumBonds.return_value = 4
    mol.GetAtoms.return_value = [Mock() for _ in range(5)]
    mol.GetBonds.return_value = [Mock() for _ in range(4)]
    return mol


@pytest.fixture(autouse=True)
def reset_environment():
    """Reset environment variables after each test."""
    original_env = os.environ.copy()
    yield
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture
def capture_logs(caplog):
    """Capture and return log messages."""
    import logging
    caplog.set_level(logging.INFO)
    return caplog