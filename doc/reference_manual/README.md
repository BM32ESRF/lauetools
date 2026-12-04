# LaueTools reference manual

- `output/LaueTools_ReferenceManual.pdf` and `.html` (one file, opens in any browser): the manual.
- `chapters/*.md`: hand-written chapters; `flowcharts.py`: flowcharts; `decisions.json`, `parameter_effects.json`, `index_terms.json`, `module_purposes.json`: data.
- `build_manual.py`: extracts the module map, notebooks map, parameters and where they are used, function catalogue and provenance from the source (`extract.py`), checks that the functions and decision parameters named in the decision table exist, then writes HTML and PDF. Run it again after a change of the code:

      python doc/reference_manual/build_manual.py

  Needs mistune 3, matplotlib, nbformat, graphviz (`dot`), LibreOffice and the system python with `uno` (`make_pdf.py`).
- The build prints the names of experiments left in the text ("possible private names"): the list must be empty.
