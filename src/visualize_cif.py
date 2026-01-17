#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple 3D visualization of a CIF file structure
"""
import sys
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from ase.io import read
from ase.data import atomic_numbers, covalent_radii

# Element colors (CPK colors)
ELEMENT_COLORS = {
    'H': '#FFFFFF', 'He': '#D9FFFF', 'Li': '#CC80FF', 'Be': '#C2FF00',
    'B': '#FFB5B5', 'C': '#909090', 'N': '#3050F8', 'O': '#FF0D0D',
    'F': '#90E050', 'Ne': '#B3E3F5', 'Na': '#AB5CF2', 'Mg': '#8AFF00',
    'Al': '#BFA6A6', 'Si': '#F0C8A0', 'P': '#FF8000', 'S': '#FFFF30',
    'Cl': '#1FF01F', 'Ar': '#80D1E3', 'K': '#8F40D4', 'Ca': '#3DFF00',
    'Fe': '#E06633', 'Cu': '#C88033', 'Zn': '#7D80B0', 'Ge': '#668F8F',
    'As': '#BD80E3', 'Se': '#FFA100', 'Br': '#A62929', 'Mo': '#54B5B5',
    'Ag': '#C0C0C0', 'Sb': '#9E63B5', 'Te': '#D47A00', 'I': '#940094',
    'Pb': '#575961', 'Bi': '#9E4FB5'
}

def get_element_color(symbol):
    """Get color for element symbol"""
    return ELEMENT_COLORS.get(symbol, '#FF1493')  # Default: deep pink

def visualize_cif(cif_path, output_path=None, show_bonds=True, bond_cutoff=3.0):
    """
    Visualize a CIF file structure in 3D
    
    Parameters:
    -----------
    cif_path : str
        Path to the CIF file
    output_path : str, optional
        Path to save the visualization (if None, just displays)
    show_bonds : bool
        Whether to show bonds between atoms
    bond_cutoff : float
        Maximum distance (Å) for drawing bonds
    """
    # Read CIF file
    try:
        atoms = read(cif_path)
    except Exception as e:
        print(f"Error reading CIF file: {e}")
        return
    
    print(f"Loaded structure: {atoms.get_chemical_formula()}")
    print(f"Number of atoms: {len(atoms)}")
    print(f"Cell parameters: {atoms.cell.lengths()}")
    
    # Get atomic positions
    positions = atoms.get_positions()
    symbols = atoms.get_chemical_symbols()
    cell = atoms.cell.lengths()
    
    # Create 3D plot
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot atoms
    for i, (pos, symbol) in enumerate(zip(positions, symbols)):
        color = get_element_color(symbol)
        # Use covalent radius for atom size
        try:
            radius = covalent_radii[atomic_numbers[symbol]]
        except:
            radius = 1.0
        
        # Plot atom as sphere (represented by large point)
        ax.scatter(pos[0], pos[1], pos[2], 
                  c=color, s=radius*200, 
                  edgecolors='black', linewidths=0.5,
                  alpha=0.8, label=symbol if i == 0 or symbol not in [s for s in symbols[:i]] else "")
    
    # Draw bonds if requested
    if show_bonds:
        for i in range(len(positions)):
            for j in range(i+1, len(positions)):
                dist = np.linalg.norm(positions[i] - positions[j])
                if dist < bond_cutoff:
                    ax.plot([positions[i][0], positions[j][0]],
                           [positions[i][1], positions[j][1]],
                           [positions[i][2], positions[j][2]],
                           'k-', alpha=0.3, linewidth=0.5)
    
    # Draw unit cell box
    if atoms.cell is not None and not np.allclose(atoms.cell.lengths(), 0):
        a, b, c = cell
        # Draw cell edges
        corners = np.array([
            [0, 0, 0], [a, 0, 0], [a, b, 0], [0, b, 0],  # bottom
            [0, 0, c], [a, 0, c], [a, b, c], [0, b, c]   # top
        ])
        
        # Draw edges of the box
        edges = [
            [0, 1], [1, 2], [2, 3], [3, 0],  # bottom
            [4, 5], [5, 6], [6, 7], [7, 4],  # top
            [0, 4], [1, 5], [2, 6], [3, 7]   # vertical
        ]
        
        for edge in edges:
            ax.plot3D(*zip(corners[edge[0]], corners[edge[1]]), 
                     'b--', alpha=0.3, linewidth=1)
    
    # Set labels and title
    ax.set_xlabel('X (Å)', fontsize=12)
    ax.set_ylabel('Y (Å)', fontsize=12)
    ax.set_zlabel('Z (Å)', fontsize=12)
    ax.set_title(f'Structure: {atoms.get_chemical_formula()}\n'
                f'{len(atoms)} atoms, Cell: {cell[0]:.2f} × {cell[1]:.2f} × {cell[2]:.2f} Å',
                fontsize=14, pad=20)
    
    # Set equal aspect ratio
    max_range = np.array([positions[:, 0].max() - positions[:, 0].min(),
                         positions[:, 1].max() - positions[:, 1].min(),
                         positions[:, 2].max() - positions[:, 2].min()]).max() / 2.0
    mid_x = (positions[:, 0].max() + positions[:, 0].min()) * 0.5
    mid_y = (positions[:, 1].max() + positions[:, 1].min()) * 0.5
    mid_z = (positions[:, 2].max() + positions[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    # Add legend (unique elements only)
    unique_elements = list(dict.fromkeys(symbols))  # Preserve order
    handles = []
    labels = []
    for elem in unique_elements:
        handles.append(plt.Line2D([0], [0], marker='o', color='w', 
                                 markerfacecolor=get_element_color(elem),
                                 markersize=10, markeredgecolor='black'))
        labels.append(elem)
    ax.legend(handles, labels, loc='upper left', bbox_to_anchor=(0, 1))
    
    plt.tight_layout()
    
    # Save or show
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\nVisualization saved to: {output_path}")
    else:
        plt.show()
    
    return fig

def main():
    parser = argparse.ArgumentParser(description='Visualize CIF file structure in 3D')
    parser.add_argument('cif_file', type=str, help='Path to CIF file')
    parser.add_argument('-o', '--output', type=str, default=None,
                       help='Output image path (if not specified, displays interactively)')
    parser.add_argument('--no-bonds', action='store_true',
                       help='Do not show bonds between atoms')
    parser.add_argument('--bond-cutoff', type=float, default=3.0,
                       help='Maximum distance (Å) for drawing bonds (default: 3.0)')
    
    args = parser.parse_args()
    
    cif_path = Path(args.cif_file)
    if not cif_path.exists():
        print(f"Error: CIF file not found: {cif_path}")
        sys.exit(1)
    
    visualize_cif(str(cif_path), args.output, 
                show_bonds=not args.no_bonds,
                bond_cutoff=args.bond_cutoff)

if __name__ == '__main__':
    # If run without arguments, use the tier1 output
    if len(sys.argv) == 1:
        cif_path = "/home/welu0750/Documents/code/AutoMat/src/test_output_tier1_3095/03_recon_cif/output_final.cif"
        if Path(cif_path).exists():
            print(f"Visualizing: {cif_path}")
            visualize_cif(cif_path, output_path=None)
        else:
            print("Usage: python visualize_cif.py <cif_file>")
            print("Or specify a CIF file path as argument")
    else:
        main()










