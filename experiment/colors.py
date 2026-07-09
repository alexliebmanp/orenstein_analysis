import cmcrameri.cm as cmc
import colorcet as cc
import cmocean
import farrow_and_ball as fab
from matplotlib.colors import LinearSegmentedColormap, rgb2hex

# cmaps
cmap_temp = cmc.vik
cmap = cmc.lipari
cmap_cyclic = cc.cm["cyclic_isoluminant"]#cmc.romaO
cmap_cyclic2 = cmocean.cm.phase #cmc.romaO
temp_palette_gen, blank = helper.colormap_generator(0,1,cmap=cmap_temp, cmap_frac=0.1)
cmap_palette_gen, blank = helper.colormap_generator(0,1,cmap=cmap, cmap_frac=0.1)
palette_temp = [helper.adjust_color_hls(temp_palette_gen(i),'l',1) for i in np.linspace(0,1,16)]
palette_cmap = [helper.adjust_color_hls(cmap_palette_gen(i),'l',1) for i in np.linspace(0,1,16)]
palette_temp_light = [helper.adjust_color_hls(temp_palette_gen(i),'l',1.5) for i in np.linspace(0,1,16)]

# palette
fabmap_dark = fab.SpectralPalette.DEEPSPEC
fabmap = fab.SpectralPalette.SPEC
fabmap_light = fab.SpectralPalette.LIGHTSPEC
palette_dark = fab.get_interpolated_palette(fabmap_dark, 16)
palette = fab.get_interpolated_palette(fabmap, 16)
palette_light = fab.get_interpolated_palette(fabmap_light, 16)