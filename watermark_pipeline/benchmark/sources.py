"""Single-source comparator registry. No claim of published-table reproduction."""
SOURCES={
 'dc_dm':('10.1109/18.923725','2001-chen-wornell-it.pdf','DC-QIM; scalar dither modulation'),
 'hess_nha2023':('10.1007/s10489-023-04903-y','2023-APIN-An effective embedding algorithm for.pdf','Section 3, Eqs. 18–21'),
 'camd_qim2024':('10.1109/TIFS.2023.3342612','2306.15896v2.pdf','Section III, Eqs. 14–16 and 22, A2 lattice'),
 'hahn_dm2026':('10.1038/s41598-026-42088-9','s41598-026-42088-9.pdf','Eqs. 5–9, 24–25; signed interpretation'),
 'entropy_lqim2018':('10.3390/e20120945','entropy-20-00945-v2.pdf','Section 2, Eqs. 1–5'),
 'interblock_dct2023':('10.3390/electronics12194117','electronics-12-04117.pdf','Section 3, Fig. 4, Eqs. 3–4'),
 'hamidi_dft_dct2018':('10.1007/s11042-018-5913-9','1911.00753v1.pdf','Algorithms 1–2, Eqs. 12–14'),
}
assert len(SOURCES)==len({v[0] for v in SOURCES.values()})==len({v[1] for v in SOURCES.values()})
