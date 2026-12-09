"""Render-head (Open3D offscreen) building blocks. Entry point: mndv_cli.py.

  commands.py  CommandsMixin - ZMQ command handlers (_cmd_*) + registration; add a protocol
               command here (and document it in docs/zmq_protocol.md)
  picking.py   PickingMixin  - screen-space point query (_query_point_at)
Scene, camera, field lines, render loop and connection stay in mndv_cli.Open3DRenderClient.
"""
