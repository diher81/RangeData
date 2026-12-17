
from rangedata.io import read_h5ad

range_data = read_h5ad("/Users/diher/Library/CloudStorage/OneDrive-WageningenUniversity&Research/InternshipTBB/Data/gast_H3K4me3_2000_bins_ctype.h5ad")

# Basic overview
print(range_data)
print("\n")
print("--------------------------------------------\n")


# Inspect cell metadata
print("cell metadata:\n", range_data.obs.head())
print("cell metadata - keys:\n", range_data.obs.keys())
print("\n")
print("--------------------------------------------\n")


# Inspect gene metadata
print("gene metadata:\n", range_data.var.head())
print("gene metadata - keys:\n", range_data.var.keys())
print("gene metadata - chromosomes:\n", range_data.var["Chromosome"].unique())
print("gene metadata - chromosome counts:\n", range_data.var["Chromosome"].value_counts())
print("\n")
print("--------------------------------------------\n")
