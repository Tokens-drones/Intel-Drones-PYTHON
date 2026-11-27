import os
import sys

# Hace importables los módulos de control_central desde pytest sin tocar sys.path en cada test.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))