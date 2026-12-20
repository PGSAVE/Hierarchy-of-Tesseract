The fractal is built on the principle of the Sierpinski trigon, but with some modifications. The shape resembles a tesseract

500.000.000 iterations 45000x45000 pix 

![image](https://github.com/user-attachments/assets/57f4a297-c7f0-4a3c-92db-1f790244c610)

![image](https://github.com/user-attachments/assets/719f7687-5327-4173-b27f-c7f7ad897afe)


![image](https://github.com/user-attachments/assets/b67ec42a-2325-4bba-b10d-f6d3a5e939ba)

here you can see Sierpinski triangles


## Research: going to 4D

Research journal (in Russian): [research/RESEARCH.md](research/RESEARCH.md).
Interactive 4D viewer: open [viewer/index.html](viewer/index.html) in a browser.

* The hexagon drawn by `main.rs` is the exact shadow of a 3D fractal, the octahedron flake
  (rule ±e₁, ±e₂, ±e₃, viewed along (1,1,1)). The "cubes" are its stepped corners.
* The same rule in 4D (±e₁…±e₄) runs on every other vertex of a tesseract, and the fractal
  it draws is the graph of W = X xor Y xor Z over a cube.
* Slicing it at W = const gives Sierpinski tetrahedra.
* Diffraction test: the Fourier transform of the `main.rs` point distribution never decays
  along 2^n times its reciprocal lattice, so the distribution has no density (it is a singular
  measure).
* Its correlation dimension is exactly log2(9 - 3*sqrt(3)) = 1.92746 (a 2x2 transfer matrix),
  confirmed by pair counting. The octagonal 4D shadow gives 2.000.
* Exact picture and full dimension spectrum: the path counts obey a "midpoint rule" (a 2D
  relative of Stern's sequence); D1 = 1.96097, D3 = 0.5*log2(9*(sqrt(73) - 7)), local
  dimensions range from log2(3) to log2(6). Draft note with proofs: research/note_draft.md.
* Quantum version (tight binding on the octahedron flake): summed electron densities reproduce
  the chaos-game picture, 38% of states at generation 6 are locked in small pieces, spectral
  dimension is about 2.296.
* Literature check: the XOR graph is known (Gibbons 2011; Tsuiki-Tsukamoto 2014); the number
  log2(9 - 3*sqrt(3)) was not found. See research/literature_math.md and literature_physics.md.

![exact density](research/figures/m_exact_density.png)

![hexagon and its 3D preimage](research/figures/e1_summary.png)
![4D fractal as a cube coloured by W](research/figures/e4_cube_W.png)
![slices W = const](research/figures/e3_slices_montage.png)

Reproduce: `pip install numpy scipy sympy pillow matplotlib`, then `python research/experiments.py`,
`python research/quantum.py`, `python research/multifractal.py`.
