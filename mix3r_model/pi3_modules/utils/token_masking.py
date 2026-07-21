import torch
import einops

def image_mask_to_attn_mask(mask, patch_size, extra_tokens, threshold):
    """
    Convert image mask to attention mask.
    Args:
        mask: (N, H, W), N: num of images
    Returns:
        intra_attn_mask: (N, T (query index), T (key index))
        inter_attn_mask: (NT, NT)

        let E = extra_tokens; TH = (H // patch_size); TW = (W // patch_size);
        where T = E + TH * TW, is the number of tokens per image
        extra tokens (E) indicates extra tokens (register tokens), appended to the front of each token sequence

        for intra attention mask, we have M[i, j, k] = 1, iff
            (1) in image i, token j and token k are both valid (i, j >= E)

        for inter attention mask, we have M[j, k] = 1, iff
            (1) token j and token k are both valid

        a token is valid if it's a register token or its contained valid pixels are more than threshold (percentage)
    """
    N, H, W = mask.shape
    TH = H // patch_size
    TW = W // patch_size
    E = extra_tokens
    T = E + TH * TW
    assert TH * patch_size == H
    assert TW * patch_size == W


    # percentage indicating how much of a patch belongs to the image mask
    token_inmask_count = einops.reduce(mask, 'n (th p1) (tw p2) -> n th tw', p1=patch_size, p2=patch_size, reduction='mean')
    token_inmask_vis_image = einops.repeat(token_inmask_count, 'n th tw -> n (th p1) (tw p2)', p1=patch_size, p2=patch_size)
    token_inmask_count = torch.cat([torch.ones((N, E), dtype=token_inmask_count.dtype, device=token_inmask_count.device),
                                    token_inmask_count.reshape(N, -1)], dim=1)  # [N, E] \cat [N, TH*TW] => [N, T]
    token_is_valid = token_inmask_count > threshold # [N, T]

    # intra_attn_mask
    intra_attn_mask = torch.stack([token_is_valid[:, :, None].expand(N, T, T),
                                   token_is_valid[:, None, :].expand(N, T, T)], dim=-1) # [N, T, T, 2]
    intra_attn_mask = intra_attn_mask.all(dim=-1) # [N, T, T]

    # inter_attn_mask
    inter_attn_mask = torch.stack([token_is_valid.reshape(N*T)[:, None].expand(N*T, N*T),
                                   token_is_valid.reshape(N*T)[None, :].expand(N*T, N*T)], dim=-1) # [N*T, N*T, 2]
    inter_attn_mask = inter_attn_mask.all(dim=-1) # [N*T, N*T]

    # intra attention mask
    return token_inmask_vis_image, intra_attn_mask, inter_attn_mask


def image_mask_to_attn_mask_asym(mask, patch_size, extra_tokens, threshold):
    """
    Convert image mask to attention mask.
    Args:
        mask: (N, H, W), N: num of images
    Returns:
        intra_attn_mask: (N, T (query index), T (key index))
        inter_attn_mask: (NT, NT)

        let E = extra_tokens; TH = (H // patch_size); TW = (W // patch_size);
        where T = E + TH * TW, is the number of tokens per image
        extra tokens (E) indicates extra tokens (register tokens), appended to the front of each token sequence

        for intra attention mask, we have M[i, j, k] = 1, iff
            (1) in image i, token j and token k are both valid (i, j >= E)

        for inter attention mask, we have M[j, k] = 1, iff
            (1) token j and token k are both valid

        a token is valid if it's a register token or its contained valid pixels are more than threshold (percentage)
    """
    N, H, W = mask.shape
    TH = H // patch_size
    TW = W // patch_size
    E = extra_tokens
    T = E + TH * TW
    assert TH * patch_size == H
    assert TW * patch_size == W


    # percentage indicating how much of a patch belongs to the image mask
    token_inmask_count = einops.reduce(mask, 'n (th p1) (tw p2) -> n th tw', p1=patch_size, p2=patch_size, reduction='mean')
    token_inmask_vis_image = einops.repeat(token_inmask_count, 'n th tw -> n (th p1) (tw p2)', p1=patch_size, p2=patch_size)
    token_inmask_count = torch.cat([torch.ones((N, E), dtype=token_inmask_count.dtype, device=token_inmask_count.device),
                                    token_inmask_count.reshape(N, -1)], dim=1)  # [N, E] \cat [N, TH*TW] => [N, T]
    K_token_is_valid = token_inmask_count > threshold       # [N, T]
    Q_token_is_valid = torch.ones_like(K_token_is_valid)    # [N, T]

    # intra_attn_mask
    intra_Q_token_is_valid = Q_token_is_valid[:, :, None].expand(N, T, T)
    intra_K_token_is_valid = K_token_is_valid[:, None, :].expand(N, T, T)
    intra_QK_valid_map = torch.stack([intra_Q_token_is_valid,
                                      intra_K_token_is_valid], dim=-1) # [N, T, T, 2]
    intra_attn_mask = (intra_QK_valid_map[..., 0] & intra_QK_valid_map[..., 1])

    # inter_attn_mask
    inter_Q_token_is_valid = Q_token_is_valid.reshape(N*T)[:, None].expand(N*T, N*T)
    inter_K_token_is_valid = K_token_is_valid.reshape(N*T)[None, :].expand(N*T, N*T)
    inter_QK_valid_map = torch.stack([inter_Q_token_is_valid,
                                      inter_K_token_is_valid], dim=-1) # [N*T, N*T, 2]
    inter_attn_mask = (inter_QK_valid_map[..., 0] & inter_QK_valid_map[..., 1])

    # intra attention mask
    return token_inmask_vis_image, intra_attn_mask, inter_attn_mask


def image_mask_to_attn_mask_easi3r(mask, patch_size, extra_tokens, threshold):
    """
    Convert image mask to attention mask.
    Args:
        mask: (N, H, W), N: num of images
    Returns:
        intra_attn_mask: (N, T (query index), T (key index))
        inter_attn_mask: (NT, NT)

        let E = extra_tokens; TH = (H // patch_size); TW = (W // patch_size);
        where T = E + TH * TW, is the number of tokens per image
        extra tokens (E) indicates extra tokens (register tokens), appended to the front of each token sequence

        for intra attention mask, we have M[i, j, k] = 1, iff
            (1) in image i, token j and token k are both valid (i, j >= E)

        for inter attention mask, we have M[j, k] = 1, iff
            (1) token j and token k are both valid

        a token is valid if it's a register token or its contained valid pixels are more than threshold (percentage)
    """
    N, H, W = mask.shape
    TH = H // patch_size
    TW = W // patch_size
    E = extra_tokens
    T = E + TH * TW
    assert TH * patch_size == H
    assert TW * patch_size == W


    # percentage indicating how much of a patch belongs to the image mask
    token_inmask_count = einops.reduce(mask, 'n (th p1) (tw p2) -> n th tw', p1=patch_size, p2=patch_size, reduction='mean')
    token_inmask_vis_image = einops.repeat(token_inmask_count, 'n th tw -> n (th p1) (tw p2)', p1=patch_size, p2=patch_size)
    token_inmask_count = torch.cat([torch.ones((N, E), dtype=token_inmask_count.dtype, device=token_inmask_count.device),
                                    token_inmask_count.reshape(N, -1)], dim=1)  # [N, E] \cat [N, TH*TW] => [N, T]
    K_token_is_valid = token_inmask_count > threshold       # [N, T]
    Q_token_is_valid = token_inmask_count > threshold       # [N, T]

    # intra_attn_mask
    intra_Q_token_is_valid = Q_token_is_valid[:, :, None].expand(N, T, T)
    intra_K_token_is_valid = K_token_is_valid[:, None, :].expand(N, T, T)
    intra_attn_mask = (intra_Q_token_is_valid & intra_K_token_is_valid) | \
                      ((~intra_Q_token_is_valid) & intra_K_token_is_valid) | \
                      ((~intra_Q_token_is_valid) & (~intra_K_token_is_valid))

    # inter_attn_mask
    inter_Q_token_is_valid = Q_token_is_valid.reshape(N*T)[:, None].expand(N*T, N*T)
    inter_K_token_is_valid = K_token_is_valid.reshape(N*T)[None, :].expand(N*T, N*T)
    
    inter_attn_mask = (inter_Q_token_is_valid & inter_K_token_is_valid) | \
                      ((~inter_Q_token_is_valid) & inter_K_token_is_valid) | \
                      ((~inter_Q_token_is_valid) & (~inter_K_token_is_valid))

    # intra attention mask
    return token_inmask_vis_image, intra_attn_mask, inter_attn_mask

if __name__ == '__main__':
    mask = torch.rand((32, 252, 252))
    token_inmask_count = einops.reduce(mask, 'n (th p1) (tw p2) -> n th tw', p1=14, p2=14, reduction='mean')


    intra_attn_mask, inter_attn_mask = image_mask_to_attn_mask(mask, 14, 5, 0.5)
    # print(intra_attn_mask.shape)
    # print(inter_attn_mask.shape)