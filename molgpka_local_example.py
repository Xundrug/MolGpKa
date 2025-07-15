#!/usr/bin/env python
# coding: utf-8

"""
MolGpKa pKa Prediction Script
Supports local prediction of a single SMILES string

Authors: Modified from Xiaolin Pan's original code
Modified: 2025
"""

import sys
import os
sys.path.append('/workspace/src')

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
from rdkit.Chem.MolStandardize import rdMolStandardize

import os.path as osp
import numpy as np
import pandas as pd
import torch

# 导入MolGpKa的本地模块
from utils.ionization_group import get_ionization_aid
from utils.descriptor import mol2vec
from utils.net import GCNNet

def load_model(model_file, device="cpu"):
    model = GCNNet().to(device)
    model.load_state_dict(torch.load(model_file, map_location=device))
    model.eval()
    return model

def model_pred(mol, aid, model, device="cpu"):
    data = mol2vec(mol, aid)
    with torch.no_grad():
        data = data.to(device)
        pKa = model(data)
        pKa = pKa.cpu().numpy()
        pka = pKa[0][0]
    return pka

def predict_acid(mol):
    model_file = "/workspace/models/weight_acid.pth"
    model_acid = load_model(model_file)

    acid_idxs = get_ionization_aid(mol, acid_or_base="acid")
    acid_res = {}
    for aid in acid_idxs:
        apka = model_pred(mol, aid, model_acid)
        acid_res.update({aid: apka})
    return acid_res

def predict_base(mol):
    model_file = "/workspace/MolGpKa/models/weight_base.pth"
    model_base = load_model(model_file)

    base_idxs = get_ionization_aid(mol, acid_or_base="base")
    base_res = {}
    for aid in base_idxs:
        bpka = model_pred(mol, aid, model_base)
        base_res.update({aid: bpka})
    return base_res

def predict_pka(smi, uncharged=True):
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"无法解析SMILES: {smi}")
        
        if uncharged:
            un = rdMolStandardize.Uncharger()
            mol = un.uncharge(mol)
            mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
        
        mol = AllChem.AddHs(mol)
        
        base_dict = predict_base(mol)
        acid_dict = predict_acid(mol)
        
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
        raise RuntimeError(f"pKa prediction error: {str(e)}")

if __name__ == "__main__":
    smi = "Clc3ccc2nccc(Cn1cccn1)c2c3"
    
    print("Local pKa prediction...")
    print(f"SMILES: {smi}")
    
    try:
        data_pka = predict_pka(smi)
        print("\nPrediction results:")
        print(f"Status: {data_pka['status']}")
        print(f"Acidic pKa: {data_pka['acidic_pka']}")
        print(f"Basic pKa: {data_pka['basic_pka']}")
        print(f"Processed molecule: {data_pka['processed_mol']}")
        
    except Exception as e:
        print(f"Prediction failed: {e}") 