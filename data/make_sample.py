"""動作確認用サンプルデータ生成（物性 = RDKit Crippen logP + ノイズ。実測値ではありません）。"""
import itertools, random
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen
from molforge.library.builder import build_library

random.seed(0); np.random.seed(0)
subs = ["*C","*CC","*CCC","*C(C)C","*O","*OC","*N","*N(C)C","*F","*Cl","*Br","*C(F)(F)F","*C#N","*C(=O)C","*C(=O)O","*c1ccccc1","*S","*C=C"]
df,_,_ = build_library("c1([*:1])ccc([*:2])cc1", {"R1":subs,"R2":subs})
df = df.sample(150, random_state=0)
y = [Crippen.MolLogP(Chem.MolFromSmiles(s)) + np.random.normal(0,0.15) for s in df.canonical_smiles]
pd.DataFrame({"smiles":df.canonical_smiles.values,"y":np.round(y,3)}).to_csv("data/sample_train.csv", index=False)
