import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.cm import ScalarMappable

def linspace(v : list, N : int):
    M = len(v)
    step = M if N == 1 else (M-1)//(N-1)
    tmp = v[0::step]
    tmp = v[:N] if len(tmp) == len(v) else tmp[:N]
    return tmp

def float_rgb_to_int(rgb) :
    r, g, b = rgb
    _max_ = 255.0
    return int(r*_max_), int(g*_max_), int(b*_max_)

def rgb_to_hex(rgb, is_float = True, diese = False) :
    r, g, b = rgb
    d = "#" if diese else ""
    if is_float : r, g, b =  float_rgb_to_int(rgb)
    return f'{d}%02x%02x%02x' % (r, g, b)

def rgb_to_hex_list(rgb, is_float = True, diese = False) :
    return [rgb_to_hex(col, is_float = is_float, diese = diese) for col in rgb]

def get_color_for_plot(N, name='viridis'):
    tmp = plt.get_cmap(name).colors
    colors = linspace(v = tmp, N = min(N, len(tmp)))
    colors_hex = rgb_to_hex_list(colors, is_float = True, diese = True)
    return colors_hex
    
if __name__ == "__main__":

    name='viridis'
    name="plasma"
    name='inferno'
    name='magma'
    name='cividis'

    N = 6+1
    tmp = plt.get_cmap(name).colors
    colors = linspace(v = tmp, N = min(N, len(tmp)))
    colors_hex = rgb_to_hex_list(colors, is_float = True, diese = True)

    print(colors)
    print(colors_hex)

    new_viridis = ListedColormap(colors)
    H = 1
    fig, ax1 = plt.subplots(H, 1, figsize=(1*16, H*4))
    plt.colorbar(ScalarMappable(cmap=new_viridis), label='new_viridis', orientation='horizontal', cax=ax1)
    plt.show()