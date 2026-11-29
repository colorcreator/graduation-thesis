import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/koyamatomoki/research/gmap_ws/install/ig_exploration'
