import os
os.environ['ATTN_BACKEND'] = 'xformers'   # Can be 'flash-attn' or 'xformers', default is 'flash-attn'
os.environ['SPCONV_ALGO'] = 'native'        # Can be 'native' or 'auto', default is 'auto'.
                                            # 'auto' is faster but will do benchmarking at the beginning.
                                            # Recommended to set to 'native' if run only once.
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'

import numpy as np
import torch
from mix3r_model.pipelines.pipeline_original import Pipeline
# from mix3r_model.pipelines.pipeline_recenter import Pipeline
from cvcg_utils.image import read_rgba, write_rgb
from cvcg_utils.mesh import write_ply
from loguru import logger
from einops import rearrange

logger.info('Started')
pipeline = Pipeline.from_pretrained(mix3r_path='/path/to/mix3r_v2.safetensors')
pipeline.cuda()

input_folder = 'assets/penguin'
output_folder = 'out_penguin_v2'

image_names = sorted(os.listdir(input_folder))
images = [read_rgba(os.path.join(input_folder, image_name)) for image_name in image_names]
pipeline.run(images, output_folder, seed=None, recenter=False)


