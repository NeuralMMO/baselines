# Colorized tracebacks (Python 3.10 lacks the 3.13+ colored traceback feature).
# Auto-imported by Python since this file sits next to the entry-point scripts.
try:
	import rich.traceback

	rich.traceback.install(show_locals=False)
except ImportError:
	pass
