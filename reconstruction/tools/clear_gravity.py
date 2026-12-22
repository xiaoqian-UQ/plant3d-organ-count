#!/usr/bin/env python3
"""COLMAP 4.2 writes a default gravity prior (0,1,0) per image; the rig cameras are tilted,
so the prior is wrong. Set it to NaN (= unknown). No-op if the table/column does not exist."""
import sqlite3
import sys

import numpy as np

db = sqlite3.connect(sys.argv[1])
try:
    db.execute("update pose_priors set gravity=?", (np.full(3, np.nan).tobytes(),))
    db.commit()
except sqlite3.OperationalError as e:
    print("clear_gravity: skipped:", e)
