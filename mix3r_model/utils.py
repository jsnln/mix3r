import torch
import torch.nn.functional as thF
import copy
import numpy as np
from PIL import Image
from tqdm import tqdm


from cvcg_utils.uv.img2mesh import make_pixel_uvs
from cvcg_utils.mesh import write_ply
from cvcg_utils.image import write_rgba

def local_xyz_img_to_K_lstsq(local_xyz_img: torch.Tensor, mask: torch.Tensor):
    """
    local_xyz_img: [B, V, H, W, 3]
    mask: [B, V, H, W]

    K: [B, V, 3, 3]
    """
    B, V, H, W, _ = local_xyz_img.shape
    uv_grid = torch.from_numpy(make_pixel_uvs(H, W, homogeneous=False)).cuda().float()

    K = torch.eye(3).cuda()[None, None].expand(B, V, 3, 3).contiguous()
    for i in range(B):
        for j in range(V):
            m = mask[i, j]  # [H, W]
            x, y, z = local_xyz_img[i, j][m].unbind(dim=-1) # [N_pix, 3]
            u, v = uv_grid[m].unbind(dim=-1) # [N_pix, 2]

            fx, cx = torch.linalg.lstsq(thF.pad((x / z)[:, None], (0, 1), value=1.0), u).solution
            fy, cy = torch.linalg.lstsq(thF.pad((y / z)[:, None], (0, 1), value=1.0), v).solution
            K[i, j, 0, 0] = fx
            K[i, j, 1, 1] = fy
            K[i, j, 0, 2] = cx
            K[i, j, 1, 2] = cy

    return K

def local_xyz_img_to_K_median(local_xyz_img: torch.Tensor, mask: torch.Tensor):
    """
    local_xyz_img: [B, V, H, W, 3]
    mask: [B, V, H, W]

    K: [B, V, 3, 3]
    """
    B, V, H, W, _ = local_xyz_img.shape
    uv_grid = torch.from_numpy(make_pixel_uvs(H, W, homogeneous=False)).cuda().float()

    cx = W / 2
    cy = H / 2

    K = torch.eye(3).cuda()[None, None].expand(B, V, 3, 3).contiguous()
    for i in range(B):
        for j in range(V):
            m = mask[i, j]  # [H, W]
            x, y, z = local_xyz_img[i, j][m].unbind(dim=-1) # [N_pix, 3]
            u, v = uv_grid[m].unbind(dim=-1) # [N_pix, 2]

            all_possible_f = torch.cat([(u - cx) / (x / z), (v - cy) / (y / z)], dim=0)
            f_est = all_possible_f.median()

            K[i, j, 0, 0] = f_est
            K[i, j, 1, 1] = f_est
            K[i, j, 0, 2] = cx
            K[i, j, 1, 2] = cy

    return K




class RecordedImgTransform:
    """
    Each RecordedImgTransform contains a crop transform and a resize transform applied in that order
    croppad: a dict looking like:
      {
       'left'. : 2,
       'right' : 3,
       'top'.  : 0,
       'bottom': -3,
      }
    positive value is crop and negative value is pad
    resize: a dict looking like:
      {
       'before': (w0, h0),
       'after. : (w1, h1)
      }
    """
    def __init__(self, croppad: dict[str, float], oldsize: tuple, newsize: tuple):
        self.croppad = croppad
        self.oldsize = oldsize
        self.newsize = newsize
    
    def inverse(self):
        left, right, top, bottom = self.croppad['left'], self.croppad['right'], self.croppad['top'], self.croppad['bottom']
        
        w0, h0 = self.oldsize       # old size
        wi, hi = w0 - left - right, h0 - top - bottom  # intermediate size (after croppad)
        w1, h1 = self.newsize       # final size

        sx = w1 / wi
        sy = h1 / hi

        # original image bbox in current frame
        xy_low  = (- sx * left, - sy * bottom)
        xy_high = (sx * (w0 - left), sy * (h0 - bottom))

        croppad_inv = {
            'left'  : xy_low[0],
            'right' : w1 - xy_high[0],
            'top'   : h1 - xy_high[1],
            'bottom': xy_low[1],
        }
        oldsize_inv = (w1, h1)
        newsize_inv = (w0, h0)

        return RecordedImgTransform(croppad_inv, oldsize_inv, newsize_inv)
    
    def compose(self, other: "RecordedImgTransform"):
        """
        apply other first, and then self
        """
        l1, r1, t1, b1 = other.croppad['left'], other.croppad['right'], other.croppad['top'], other.croppad['bottom']
        l2, r2, t2, b2 = self.croppad['left'], self.croppad['right'], self.croppad['top'], self.croppad['bottom']
        
        w0, h0 = other.oldsize       # old size
        wi, hi = w0 - l1 - r1, h0 - t1 - b1  # intermediate size (after croppad)
        w1, h1 = other.newsize       # final size

        sx = w1 / wi
        sy = h1 / hi

        # composed croppad bbox in original frame
        xy_high = (w1 - r2) / sx + l1, (h1 - t2) / sy + b1
        xy_low  = l2 / sx + l1, b2 / sy + b1

        croppad_comp = {
            'left'  : xy_low[0],
            'right' : w0 - xy_high[0],
            'top'   : h0 - xy_high[1],
            'bottom': xy_low[1],
        }

        oldsize_comp = (w0, h0)
        newsize_comp = copy.copy(self.newsize)

        return RecordedImgTransform(croppad_comp, oldsize_comp, newsize_comp)

    def apply_to_pil(self, img: Image.Image):
        assert img.size == self.oldsize

        w0, h0 = self.oldsize
        l, r, t, b = self.croppad['left'], self.croppad['right'], self.croppad['top'], self.croppad['bottom']
        left, upper, right, lower = l, t, w0 - r, h0 - b
        img = img.crop((left, upper, right, lower))
        
        w1, h1 = self.newsize
        img = img.resize((w1, h1))

        return img

    def apply_to_tensor(self, tensor: torch.Tensor, kwargs: dict={}):
        """
        tensor: [B, C, H, W]
        """
        assert len(tensor.shape) == 4
        B, C, h0, w0 = tensor.shape
        assert (w0, h0) == self.oldsize

        l, r, t, b = self.croppad['left'], self.croppad['right'], self.croppad['top'], self.croppad['bottom']
        w1, h1 = self.newsize

        axis_x = (torch.linspace(0, w1-1, w1, device=tensor.device) + 0.5) / w1
        axis_y = (torch.linspace(0, h1-1, h1, device=tensor.device) + 0.5) / h1

        # compute coordinate transform
        axis_x = 2 * ((w0-l-r) * axis_x + l) / w0 - 1
        axis_y = 2 * ((h0-t-b) * axis_y + t) / h0 - 1

        grid = torch.stack([axis_x[None, :].expand(h1, w1),
                            axis_y[:, None].expand(h1, w1)], -1)  # [h1, w1, 2]
        grid = grid[None].expand(B, -1, -1, -1) # [B, h1, w1, 2]

        original_dtype = tensor.dtype
        resampled = thF.grid_sample(tensor.float(), grid, align_corners=False, **kwargs).to(original_dtype)
        return resampled


@torch.no_grad()
def get_pervoxel_point_count(voxel_list, voxel_res, point_list, mask_list, voxel_scale=1.0):
    """
    point_list: [T_im, P, 3], each `point_list[j]` corresponds to an image patch, and contains all points in it
    mask_list:  [T_im, P], a boolean mask of valid points for above

    voxel_list:   [T_ss, 3], containing the integer voxel indices in a slat, partitioning the range [-0.5, 0.5]^3 with resolution `voxel_res`

    Out:

    point_count: [T_ss, T_im]
    """
    T_im, P, _ = point_list.shape
    T_ss, _ = voxel_list.shape
    assert voxel_list.shape[1] == 3

    point_list[~mask_list] = 100.0  # so these are never counted
    
    voxel_bmin = voxel_list / voxel_res - 0.5        # [T_ss, 3]
    voxel_bmax = (voxel_list + 1) / voxel_res - 0.5  # [T_ss, 3]
    if voxel_scale != 1.0:
        assert voxel_scale > 0.
        voxel_center = (voxel_bmin + voxel_bmax) / 2
        voxel_bmin = voxel_center + (voxel_bmin - voxel_center) * voxel_scale
        voxel_bmax = voxel_center + (voxel_bmax - voxel_center) * voxel_scale

    points_expanded = point_list[None].expand(T_ss, T_im, P, 3)   # [T_ss, T_im, P, 3], expanded for bound checks
    bc_xmin = points_expanded[..., 0] >= voxel_bmin[..., 0][:, None, None]   # [T_ss, T_im, P] and [T_ss, 1, 1]
    bc_xmax = points_expanded[..., 0] <  voxel_bmax[..., 0][:, None, None]   # [T_ss, T_im, P] and [T_ss, 1, 1]
    bc_ymin = points_expanded[..., 1] >= voxel_bmin[..., 1][:, None, None]   # [T_ss, T_im, P] and [T_ss, 1, 1]
    bc_ymax = points_expanded[..., 1] <  voxel_bmax[..., 1][:, None, None]   # [T_ss, T_im, P] and [T_ss, 1, 1]
    bc_zmin = points_expanded[..., 2] >= voxel_bmin[..., 2][:, None, None]   # [T_ss, T_im, P] and [T_ss, 1, 1]
    bc_zmax = points_expanded[..., 2] <  voxel_bmax[..., 2][:, None, None]   # [T_ss, T_im, P] and [T_ss, 1, 1]

    point_inclusion = bc_xmin & bc_xmax & bc_ymin & bc_ymax & bc_zmin & bc_zmax # [T_ss, T_im, P], bool, indicating if voxel[i] contains point[j, k]
    del points_expanded, bc_xmin, bc_xmax, bc_ymin, bc_ymax, bc_zmin, bc_zmax
    torch.cuda.empty_cache()
    
    point_count = point_inclusion.sum(-1)   # [T_ss, T_im]
    torch.cuda.empty_cache()

    # return point_inclusion, point_count
    return point_count

@torch.no_grad()
def get_pervoxel_point_count_chunks(voxel_list, voxel_res, point_list, mask_list, voxel_scale=1.0):
    """
    point_list: [T_im, P, 3], each `point_list[j]` corresponds to an image patch, and contains all points in it
    mask_list:  [T_im, P], a boolean mask of valid points for above

    voxel_list:   [T_ss, 3], containing the integer voxel indices in a slat, partitioning the range [-0.5, 0.5]^3 with resolution `voxel_res`

    Out:

    point_count: [T_ss, T_im]
    """

    out_count_list = []
    for voxel_list_chunk in tqdm(torch.split(voxel_list, 10, dim=0)):
        point_count_chunk = get_pervoxel_point_count(voxel_list_chunk, voxel_res, point_list, mask_list, voxel_scale)
        torch.cuda.empty_cache()
        out_count_list.append(point_count_chunk)
    point_count = torch.cat(out_count_list, 0)

    return point_count

