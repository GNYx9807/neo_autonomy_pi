"""Forensic BlackBox recorder and static HTML/SVG report generator."""

from neo.blackbox.recorder import BlackBoxRecorder, BlackBoxSample
from neo.blackbox.report import render_flight_report_html

__all__ = ["BlackBoxRecorder", "BlackBoxSample", "render_flight_report_html"]
