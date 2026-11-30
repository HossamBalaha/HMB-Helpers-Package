# Import the matplotlib library for backend configuration.
import matplotlib

# Force the non-interactive Agg backend so test runs never open GUI windows.
matplotlib.use("Agg")
