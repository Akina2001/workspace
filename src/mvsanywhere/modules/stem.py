import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

# from mvsanywhere.modules.motion_module.motion_module import 

class ConvGNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, groups=8) -> None:
        super().__init__()

        self.conv = nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=False)
        self.norm = nn.GroupNorm(num_groups=min(groups, out_ch), num_channels=out_ch)
        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.relu(self.norm(self.conv(x)))


def masked_max_pool2d(x, mask, kernel=2, stride=2):
    neg_inf = torch.finfo(x.dtype).min
    x_ = x.masked_fill(~mask.bool(), neg_inf)
    x_p = F.max_pool2d(x_, kernel, stride)
    m_p = F.max_pool2d(mask, kernel, stride)
    x_p = torch.where(m_p.bool(), x_p, torch.zeros_like(x_p))
    return x_p, m_p

def build_2d_sincos_pos_embed(d_model, h, w, device):
    assert d_model % 2 == 0
    d_half = d_model // 2

    def sincos_1d(length, dim):
        pos = torch.linspace(0, 1, steps=length, device=device)
        dim_t = torch.arange(dim // 2, device=device) / (dim / 2)
        freq = 1.0 / (10000 ** dim_t)
        ang = pos[:, None] * freq[None, :]
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)

    pe_y = sincos_1d(h, d_half)
    pe_x = sincos_1d(w, d_half)
    pe = torch.cat([
        torch.cat([pe_y[y].expand(w, -1), pe_x], dim=1).unsqueeze(0)
        for y in range(h)
    ], dim=0)
    return pe.view(h*w, d_model)


class SparsePromptPatchEmbed(nn.Module):
    def __init__(self, in_channels=2, embed_dim=768, add_coords=True) -> None:
        super().__init__()
        
        self.add_coords = add_coords
        if add_coords:
            in_ch = in_channels + 2
        
        channels = [64, 128, 256, 512]
        self.stem = nn.Sequential(
            ConvGNReLU(in_ch, channels[0]),
            ConvGNReLU(channels[0], channels[0])
        )
        self.stage1 = nn.ModuleList([ConvGNReLU(channels[i], channels[i+1]) for i in range(3)])
        self.stage2 = nn.ModuleList([ConvGNReLU(channels[i+1], channels[i+1]) for i in range(3)])

        self.proj = nn.Conv2d(channels[-1], embed_dim, kernel_size=1, bias=True)
        self.token_ln = nn.LayerNorm(embed_dim)

    @staticmethod
    def _coords(B, H, W, device):
        ys = torch.linspace(-1, 1, steps=H, device=device).view(1, 1, H, 1).expand(B, 1, H, W)
        xs = torch.linspace(-1, 1, steps=W, device=device).view(1, 1, 1, W).expand(B, 1, H, W)
        return ys, xs

    def forward(self, x, mask, mask_tokens=False):
        B, _, H, W = x.shape
        assert H % 16 == 0 and W % 16 == 0
        device = x.device

        if self.add_coords:
            ys, xs = self._coords(B, H, W, device)
            x = torch.cat([x, ys, xs], dim=1)

        x = self.stem(x)
        x, m = masked_max_pool2d(x, mask)

        for i in range(3):
            x = self.stage1[i](x); x = self.stage2[i](x)
            x, m = masked_max_pool2d(x, m)

        x = self.proj(x)
        B, D, Hf, Wf = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        
        tokens = self.token_ln(tokens)
        pos = build_2d_sincos_pos_embed(D, Hf, Wf, device)
        tokens = tokens + pos.unsqueeze(0)

        if mask_tokens:
            attn_mask = (m.reshape(B, -1) > 0)
            tokens = tokens.masked_fill(~attn_mask.unsqueeze(-1), 0.0)
            
            return tokens, attn_mask
        return tokens

if __name__=="__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SparsePromptPatchEmbed(in_channels=2, embed_dim=768).to(device)
    model.eval()
    
    x = torch.zeros(1, 2, 480, 640, device=device)

    num_pts = 1000
    y_coords = torch.randint(0, 480, (num_pts,))
    x_coords = torch.randint(0, 640, (num_pts,))
    depths = torch.rand(num_pts) * 100 + 1  # depth in [1, 51] meters

    depths = (depths - depths.min()) / (depths.max()-depths.min())

    x_coords = x_coords.to(device)
    y_coords = y_coords.to(device)
    depths = depths.to(device)

    x[0, 0, y_coords, x_coords] = 1.0      # mask = 1
    x[0, 1, y_coords, x_coords] = depths   # depth values

    mask = x[:, 0].unsqueeze(1)

    with torch.no_grad():
        output,_ = model(x, mask, True)
    
    import ipdb; ipdb.set_trace()
    output = output.squeeze().view(30, 40,-1).permute(2,0,1)
    feat_vis = cv2.normalize(output[0].cpu().numpy(), None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    feat_vis = cv2.applyColorMap(feat_vis, cv2.COLORMAP_JET)
    cv2.imwrite("feat.png", feat_vis) 

    depth_vis = cv2.normalize(x.squeeze()[1].cpu().numpy(), None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
    cv2.imwrite("depth.png", depth_vis) 