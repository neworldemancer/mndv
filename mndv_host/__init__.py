"""Host (PyQt6 UI + ZMQ server) building blocks. Entry point: mndv.py.

Module map (one concern per module, so a task usually touches one file):
  common.py    paths, logger, child-process .out helpers
  dialogs.py   DatasetDialog (frames picker), BatchChoiceDialog
  viewport.py  ViewportWidget (one render head's image + mouse camera control)
  clients.py   ClientsMixin  - spawn/kill heads + display clients, ZMQ callbacks, settings sync
  filters.py   FiltersMixin  - Filter tab: label masks, charge percentile range, point masks
  panel.py     PanelMixin    - builds the right-hand control panel (all tabs/widgets)
  controls.py  ControlsMixin - slider/checkbox handlers, viewport maximize, animation
  data_io.py   DataMixin     - generate/save/load datasets, build/load frames
"""
