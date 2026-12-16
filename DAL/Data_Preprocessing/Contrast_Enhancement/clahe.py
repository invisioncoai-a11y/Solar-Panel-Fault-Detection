"""OP-08: native uint8 OpenCV CPU CLAHE; grid means tile counts (x,y)."""
import cv2
import numpy as np
from .contrast_validator import ContrastOperation, finite_positive


def tile_geometry(shape, grid, clip_limit):
    h,w = shape; gx,gy = grid
    # OpenCV adds a full grid count on a divisible axis if the other is not divisible.
    pad_x,pad_y = (0,0) if w%gx==h%gy==0 else (gx-w%gx,gy-h%gy)
    tw,th = (w+pad_x)//gx,(h+pad_y)//gy
    return {'grid_counts_xy':[gx,gy],'tile_pixels_wh':[tw,th], 'padding_right_bottom':[pad_x,pad_y],
            'effective_clip_bin_count':max(1,int(clip_limit*tw*th/256)),
            'padding_mode':'BORDER_REFLECT_101','interpolation':'bilinear between tile-centre LUTs'}


class CLAHEOperation(ContrastOperation):
    operation_id = 'OP-08'
    operation_name = 'clahe'

    def __init__(self, params=None):
        p = self.check_params(params, ('tile_grid','clip_limit'))
        grid = p.get('tile_grid',[2,2])
        if not isinstance(grid,(list,tuple)) or len(grid)!=2 or any(type(v) is not int or v<=0 for v in grid):
            raise ValueError('tile_grid must contain two positive integer tile counts (x,y).')
        if grid[0]>24 or grid[1]>40:
            raise ValueError('CLAHE grid cannot exceed native image dimensions.')
        p['tile_grid']=list(grid); p['clip_limit']=finite_positive(p.get('clip_limit',2.0),'clip_limit')
        super().__init__(p)
        self.engine=cv2.createCLAHE(clipLimit=p['clip_limit'],tileGridSize=tuple(grid))
        self.geometry=tile_geometry((40,24),grid,p['clip_limit'])

    def transform(self,array):
        self.validate_input(array)
        result=(self.engine.apply(array).astype(np.float64)/255.0).astype(np.float32)
        self.validate_output(result)
        return result
