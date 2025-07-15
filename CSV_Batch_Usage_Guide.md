# MolGpKa CSV Batch Processing Guide

## Overview
This guide explains how to use the updated `molgpka_batch_example.py` script for batch pKa prediction from CSV files.

## Features
- **CSV Input**: Read SMILES from CSV files
- **Flexible Column Detection**: Automatically detects common SMILES column names
- **Batch Processing**: Process multiple compounds efficiently
- **CSV Output**: Save results with timestamp
- **Command Line Interface**: Easy to use with parameters
- **Error Handling**: Robust error handling for invalid SMILES

## Usage

### 1. Basic Usage with Arguments
```bash
dzdo docker run --rm \
  -v /work/hat170/CNS_MPO:/workspace \
  alexatrise/molgpka \
  python /workspace/MolGpKa/molgpka_batch_example.py \
  -i /workspace/data/test_molecules.csv \
  -o /workspace/data/result/my_results.csv \
  -c SMILES
```

### 2. Command Line Arguments

| Argument | Description | Default | Required |
|----------|-------------|---------|----------|
| `-i, --input` | Input CSV file path | None | Yes |
| `-o, --output` | Output CSV file path | Auto-generated with timestamp | No |
| `-c, --column` | SMILES column name | "SMILES" | No |

### 3. CSV Input Format

Your input CSV should contain a column with SMILES strings. The script will automatically detect common column names:

**Supported column names:**
- `SMILES`
- `smiles`
- `Smiles`
- `SMI`
- `smi`

**Example CSV format:**
```csv
SMILES,Name,Description
Clc3ccc2nccc(Cn1cccn1)c2c3,Compound_1,Original example compound
CN(C)CCCN1C2=CC=CC=C2SC2=C1C=C(C=C2)C(C)=O,Compound_2,Heterocyclic compound
CC(=O)Nc1ccc(O)cc1,Acetaminophen,Common analgesic drug
```

### 4. Output Format

The output CSV contains the following columns:

| Column | Description |
|--------|-------------|
| `SMILES` | Original SMILES string |
| `Status` | HTTP-style status code (200 = success, 500 = error) |
| `Message` | Success/error message |
| `Acidic_pKa` | Acidic pKa values (format: atom_index:pKa_value) |
| `Basic_pKa` | Basic pKa values (format: atom_index:pKa_value) |
| `Processed_Mol` | Processed molecule SMILES |

**Example output:**
```csv
SMILES,Status,Message,Acidic_pKa,Basic_pKa,Processed_Mol
Clc3ccc2nccc(Cn1cccn1)c2c3,200,Success,,5:4.15; 14:3.48,[H]c1nc2c([H])c([H])c(Cl)...
CC(=O)Nc1ccc(O)cc1,200,Success,17:10.10; 14:13.84,3:4.60,[H]Oc1c([H])c([H])c(N([H])...
```

### 5. Default Test Mode

If you run the script without arguments, it will use built-in test data:

```bash
dzdo docker run --rm \
  -v /work/hat170/CNS_MPO:/workspace \
  alexatrise/molgpka \
  python /workspace/MolGpKa/molgpka_batch_example.py
```

This will process 5 test compounds and save results to `/workspace/data/result/pka_results_test_TIMESTAMP.csv`

### 6. Output Directory

Results are saved to `/work/hat170/CNS_MPO/data/result/` which is mapped to `/workspace/data/result/` inside the container.

Default output filename format: `pka_results_YYYYMMDD_HHMMSS.csv`

## Examples

### Example 1: Basic Usage
```bash
dzdo docker run --rm \
  -v /work/hat170/CNS_MPO:/workspace \
  alexatrise/molgpka \
  python /workspace/MolGpKa/molgpka_batch_example.py \
  -i /workspace/data/test_molecules.csv
```

### Example 2: Custom Output Path
```bash
dzdo docker run --rm \
  -v /work/hat170/CNS_MPO:/workspace \
  alexatrise/molgpka \
  python /workspace/MolGpKa/molgpka_batch_example.py \
  -i /workspace/data/test_molecules.csv \
  -o /workspace/data/result/my_custom_results.csv
```

### Example 3: Different Column Name
```bash
dzdo docker run --rm \
  -v /work/hat170/CNS_MPO:/workspace \
  alexatrise/molgpka \
  python /workspace/MolGpKa/molgpka_batch_example.py \
  -i /workspace/data/compounds.csv \
  -c "Canonical_SMILES"
```

## Error Handling

The script handles various error conditions:

1. **Missing input file**: Clear error message if file doesn't exist
2. **Missing SMILES column**: Automatically tries common column names
3. **Invalid SMILES**: Individual compounds that fail are marked with status 500
4. **Empty data**: Filters out empty or NaN SMILES entries

## Performance Tips

1. **Large datasets**: The script processes compounds sequentially. For very large datasets, consider splitting into smaller batches.
2. **Memory usage**: Each model is loaded fresh for each prediction to avoid memory issues.
3. **Output monitoring**: Progress is shown in real-time with success/failure indicators.

## Troubleshooting

### Common Issues

1. **Permission denied**: Make sure the output directory is writable
2. **File not found**: Check that the input file path is correct and accessible in the container
3. **Column not found**: Verify the SMILES column name or let the script auto-detect

### Debug Tips

1. Check the container file mapping with `ls /workspace/data/`
2. Verify CSV format with `head -n 5 /workspace/data/your_file.csv`
3. Test with a small subset first

## File Structure

```
/work/hat170/CNS_MPO/
├── MolGpKa/
│   ├── molgpka_batch_example.py  # Main batch processing script
│   ├── models/                   # Pre-trained models
│   └── src/                      # Source code
└── data/
    ├── test_molecules.csv        # Example input file
    └── result/                   # Output directory
        └── pka_results_*.csv     # Result files
``` 