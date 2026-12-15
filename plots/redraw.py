"""Redraw the figures in the English paper from the model data."""
from branches import stability
from reversal import direction
from peaks import peaks, orbits
from initial import initial
from critical import locus
from family import wedge, profiles, hopf_family
from window import window
from spectrum import transition
from control_surface import control
from feedback import controlportraits

if __name__ == "__main__":
    for draw in (stability, peaks, orbits, hopf_family, direction, initial, locus, wedge,
                 profiles, window, transition, control, controlportraits):
        draw()
