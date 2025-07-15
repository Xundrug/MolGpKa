#!/usr/bin/env python
# coding: utf-8

"""
MolGpKa Batch pKa Prediction Script
Supports batch prediction of multiple SMILES from CSV input and outputs results in CSV format

Authors: Modified from Xiaolin Pan's original code
Modified: 2025
"""

import sys
import os
import pandas as pd
import argparse
from datetime import datetime
sys.path.append('/workspace/MolGpKa/src')

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
from rdkit.Chem.MolStandardize import rdMolStandardize

import os.path as osp
import numpy as np
import torch

# Import MolGpKa local modules
from utils.ionization_group import get_ionization_aid
from utils.descriptor import mol2vec
from utils.net import GCNNet

def load_model(model_file, device="cpu"):
    """Load pre-trained model"""
    model = GCNNet().to(device)
    model.load_state_dict(torch.load(model_file, map_location=device))
    model.eval()
    return model

def model_pred(mol, aid, model, device="cpu"):
    """Predict using the model"""
    data = mol2vec(mol, aid)
    with torch.no_grad():
        data = data.to(device)
        pKa = model(data)
        pKa = pKa.cpu().numpy()
        pka = pKa[0][0]
    return pka

def predict_acid(mol):
    """Predict acidic pKa values"""
    model_file = "/workspace/MolGpKa/models/weight_acid.pth"
    model_acid = load_model(model_file)

    acid_idxs = get_ionization_aid(mol, acid_or_base="acid")
    acid_res = {}
    for aid in acid_idxs:
        apka = model_pred(mol, aid, model_acid)
        acid_res.update({aid: apka})
    return acid_res

def predict_base(mol):
    """Predict basic pKa values"""
    model_file = "/workspace/MolGpKa/models/weight_base.pth"
    model_base = load_model(model_file)

    base_idxs = get_ionization_aid(mol, acid_or_base="base")
    base_res = {}
    for aid in base_idxs:
        bpka = model_pred(mol, aid, model_base)
        base_res.update({aid: bpka})
    return base_res

def predict_pka(smi, uncharged=True):
    """
    Local pKa prediction function
    
    Args:
    - smi: SMILES string
    - uncharged: Whether to remove charges
    
    Returns:
    - Dictionary containing acidic and basic pKa prediction results
    """
    try:
        # Create molecule from SMILES
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Unable to parse SMILES: {smi}")
        
        # Uncharge processing
        if uncharged:
            un = rdMolStandardize.Uncharger()
            mol = un.uncharge(mol)
            mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
        
        # Add hydrogen atoms
        mol = AllChem.AddHs(mol)
        
        # Predict acidic and basic pKa
        base_dict = predict_base(mol)
        acid_dict = predict_acid(mol)
        
        # Format results
        pka_data = {
            'status': 200,
            'message': 'Success',
            'smiles': smi,
            'acidic_pka': acid_dict,
            'basic_pka': base_dict,
            'processed_mol': Chem.MolToSmiles(mol)
        }
        
        return pka_data
        
    except Exception as e:
        return {
            'status': 500,
            'message': f'Error: {str(e)}',
            'smiles': smi,
            'acidic_pka': {},
            'basic_pka': {},
            'processed_mol': ''
        }

def read_smiles_from_csv(input_file, smiles_column='SMILES'):
    """
    Read SMILES from CSV file
    
    Args:
    - input_file: Path to input CSV file
    - smiles_column: Column name containing SMILES strings
    
    Returns:
    - List of SMILES strings
    """
    try:
        df = pd.read_csv(input_file)
        
        # Check if SMILES column exists
        if smiles_column not in df.columns:
            # Try common column names
            possible_columns = ['smiles', 'Smiles', 'SMILES', 'smi', 'SMI']
            found_column = None
            for col in possible_columns:
                if col in df.columns:
                    found_column = col
                    break
            
            if found_column:
                smiles_column = found_column
                print(f"Using column '{smiles_column}' for SMILES")
            else:
                raise ValueError(f"SMILES column not found. Available columns: {list(df.columns)}")
        
        # Remove empty or NaN values
        smiles_list = df[smiles_column].dropna().tolist()
        smiles_list = [smi.strip() for smi in smiles_list if smi.strip()]
        
        print(f"Successfully read {len(smiles_list)} SMILES from {input_file}")
        return smiles_list
        
    except Exception as e:
        raise ValueError(f"Error reading CSV file: {str(e)}")

def batch_predict(smiles_list):
    """
    Batch predict pKa values
    
    Args:
    - smiles_list: List of SMILES strings
    
    Returns:
    - List of prediction results
    """
    results = []
    
    for i, smi in enumerate(smiles_list):
        print(f"Processing {i+1}/{len(smiles_list)}: {smi}")
        
        result = predict_pka(smi)
        results.append(result)
        
        # Show progress
        if result['status'] == 200:
            print(f"  ✓ Success - Acidic pKa: {len(result['acidic_pka'])}, Basic pKa: {len(result['basic_pka'])}")
        else:
            print(f"  ✗ Failed - {result['message']}")
    
    return results

def format_pka_values(pka_dict):
    """Format pKa value dictionary to string"""
    if not pka_dict:
        return ""
    
    formatted_values = []
    for atom_idx, pka_val in pka_dict.items():
        formatted_values.append(f"{atom_idx}:{pka_val:.2f}")
    
    return "; ".join(formatted_values)

def save_results_to_csv(results, output_file):
    """Save results to CSV file"""
    
    formatted_results = []
    for result in results:
        formatted_result = {
            'SMILES': result['smiles'],
            'Status': result['status'],
            'Message': result['message'],
            'Acidic_pKa': format_pka_values(result['acidic_pka']),
            'Basic_pKa': format_pka_values(result['basic_pka']),
            'Processed_Mol': result['processed_mol']
        }
        formatted_results.append(formatted_result)
    
    df = pd.DataFrame(formatted_results)
    df.to_csv(output_file, index=False)
    print(f"\nResults saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description="MolGpKa Batch pKa Prediction")
    parser.add_argument("-i", "--input", required=True, help="Input CSV file path")
    parser.add_argument("-o", "--output", help="Output CSV file path")
    parser.add_argument("-c", "--column", default="SMILES", help="SMILES column name (default: SMILES)")
    
    args = parser.parse_args()
    
    # Set default output path if not provided
    if not args.output:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"/workspace/data/result/pka_results_{timestamp}.csv"
    
    # Ensure output directory exists
    output_dir = os.path.dirname(args.output)
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Read SMILES from CSV
        print("Starting batch pKa prediction...")
        print(f"Input file: {args.input}")
        print(f"Output file: {args.output}")
        print(f"SMILES column: {args.column}")
        print("=" * 50)
        
        smiles_list = read_smiles_from_csv(args.input, args.column)
        
        # Batch prediction
        results = batch_predict(smiles_list)
        
        # Save results
        save_results_to_csv(results, args.output)
        
        # Show summary
        print("\nPrediction Summary:")
        print("=" * 50)
        success_count = sum(1 for r in results if r['status'] == 200)
        print(f"Successful predictions: {success_count}/{len(results)}")
        print(f"Failed predictions: {len(results) - success_count}/{len(results)}")
        
        # Show detailed results for first few compounds
        print("\nDetailed results (first 5 compounds):")
        for i, result in enumerate(results[:5]):
            print(f"\n{i+1}. {result['smiles']}")
            if result['status'] == 200:
                print(f"   Acidic pKa: {result['acidic_pka']}")
                print(f"   Basic pKa: {result['basic_pka']}")
            else:
                print(f"   Error: {result['message']}")
        
        if len(results) > 5:
            print(f"\n... and {len(results) - 5} more compounds")
            
    except Exception as e:
        print(f"Error: {str(e)}")
        return 1
    
    return 0

if __name__ == "__main__":
    # Example usage when run without arguments
    if len(sys.argv) == 1:
        print("Example usage:")
        print("python molgpka_batch_example.py -i input.csv -o output.csv -c SMILES")
        print("\nRunning with default test data...")
        
        # Create test data
        test_smiles = [
            "Clc3ccc2nccc(Cn1cccn1)c2c3",  # Original example
            "CN(C)CCCN1C2=CC=CC=C2SC2=C1C=C(C=C2)C(C)=O",  # From documentation
            "CC(=O)Nc1ccc(O)cc1",  # Acetaminophen
            "CC(C)Cc1ccc(C(C)C(=O)O)cc1",  # Ibuprofen
            "Cc1c(C)c2ccc(C)cc2[nH]c1=O",  # Simple pyrrole compound
        ]
        
        print(f"Processing {len(test_smiles)} test SMILES...")
        print("=" * 50)
        
        # Batch prediction
        results = batch_predict(test_smiles)
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"/workspace/data/result/pka_results_test_{timestamp}.csv"
        save_results_to_csv(results, output_file)
        
        # Show summary
        print("\nTest Prediction Summary:")
        print("=" * 50)
        success_count = sum(1 for r in results if r['status'] == 200)
        print(f"Successful predictions: {success_count}/{len(results)}")
        print(f"Failed predictions: {len(results) - success_count}/{len(results)}")
        
        # Show detailed results
        for i, result in enumerate(results):
            print(f"\n{i+1}. {result['smiles']}")
            if result['status'] == 200:
                print(f"   Acidic pKa: {result['acidic_pka']}")
                print(f"   Basic pKa: {result['basic_pka']}")
            else:
                print(f"   Error: {result['message']}")
    else:
        sys.exit(main()) 