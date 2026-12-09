"""Display-client renderers (sample inspection). Entry point: display_client.py.

One renderer per file — a task on one data kind touches one module:
  base.py        BaseRenderer (shared label/charge/head-rank helpers), npz/nd.pkl loaders
  generic.py     GenericRenderer — fallback for unknown kinds
  tabular.py     TabularClassificationRenderer (e.g. diabetes)
  text.py        TextClassificationRenderer (IMDB / amazon_polarity)
  timeseries.py  TimeSeriesRegressionRenderer (climate, peaks)
Kind -> renderer routing: display_client._build_dispatch() + mndv_constants.KIND_RENDERERS.
"""
