from typing import Any
import torch as tf
import numpy as np
import cv2
from torch.nn.functional import conv2d
from torch.distributions import Normal
import math
import torch
from torch import nn
import torch.nn.functional as F
from math import ceil
def np_to_tensor(npdata):
    d = npdata.transpose(2,0,1)
    d = torch.from_numpy(d)
    d = d.float()/255.0
    d = d.unsqueeze(0)
    return d
def tensor_to_numpy(tendata):
    d = tendata.squeeze().permute(1,2,0)
    d = d.detach().numpy()*255
    return d
class ConvRelu(nn.Module):
    def __init__(self, inplanes, planes, kernel_size=3, stride=1, dilation=1, bias=False):
        super(ConvRelu, self).__init__()

        self.block = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size, stride=stride, padding=dilation, dilation=dilation, bias=bias),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)
class Cnn_pp(nn.Module):
    def __init__(self):
        super(Cnn_pp, self).__init__()
        self.convlist = nn.ModuleList()
        self.chanel = 16
        self.out_dim = 11
        self.conv_confg = [ 
          [3, self.chanel, 3, 2, 1, False], 
          [self.chanel, self.chanel*2, 3, 2, 1, False],
          [self.chanel*2, self.chanel*2, 3, 2, 1, False], 
          [self.chanel*2, self.chanel*2, 3, 2, 1, False],
          [self.chanel*2, self.chanel*2, 3, 2, 1, False],]
        for i in self.conv_confg:
          self.convlist.append(ConvRelu(*i))
        self.fn1 = nn.Linear(2048,64)
        self.fn2 = nn.Linear(64,self.out_dim)
        self.f = FilterCompose()
    def forward(self, x):
      image = x
      x = F.interpolate(x, (256,256))
      for i in self.convlist:
        x = i(x)
      x = x.flatten(1)
      x = self.fn1(x)
      x = self.fn2(x)
      res = self.f(image, x)
      return res
def DarkChannel(im):
    r = im[:,0,:,:]
    g = im[:,1,:,:]
    b = im[:,2,:,:]
    dc = torch.minimum(torch.minimum(r, g), b)
    return dc
def AtmLight(im, dark):
    [b,c,w, h] = im.shape[0:4]
    imsz = h * w
    numpx = int(max(math.floor(imsz / 1000), 1))
    darkvec = dark.reshape(b,imsz)
    imvec = im.reshape(b, c, imsz)

    indices = darkvec.argsort(1)
    indices = indices[:, (imsz - numpx):imsz]

    atmsum = torch.zeros([b, c, 1,1]).to(im.device)
    for ind in range(1, numpx):
        atmsum = atmsum + imvec[[i for i in range(b)],:,indices[:,ind]].unsqueeze(2).unsqueeze(3)

    A = atmsum / numpx
    A = torch.clamp(A, min=1e-2)
    return A
def DarkIcA(im, A):
    
    im3 = torch.empty(*im.shape, dtype=torch.float32)
    # im3 = im / A
    im3 = im / (A + 1e-6)
    im3 = torch.clamp(im3, max=10)
    return DarkChannel(im3)
def genmask(data):

    # data = torch.randn(2,3,416,416)
    dark = torch.zeros((data.shape[0], data.shape[2], data.shape[3])).to(data.device)
    defog_A = torch.zeros((data.shape[0], data.shape[1])).to(data.device)
    IcA = torch.zeros((data.shape[0], data.shape[2], data.shape[3])).to(data.device)
        # print("**************************")
    dark = DarkChannel(data)
    defog_A = AtmLight(data, dark).to(data.device)
    IcA = DarkIcA(data, defog_A)
    return defog_A, IcA
class GaussianBlur(nn.Module):
    def __init__(self, kernel_size, sigma):
        super(GaussianBlur, self).__init__()
        self.kernel_size = kernel_size
        self.sigma = sigma

        self.padding = (kernel_size - 1) // 2
        self.blur = nn.Conv2d(3, 3, self.kernel_size, padding=self.padding, bias=False)

        self._create_kernel()

    def _create_kernel(self):
        kernel = torch.exp(-(torch.arange(self.kernel_size) - self.padding) ** 2 / (2 * self.sigma ** 2))
        kernel = kernel / torch.sum(kernel)
        kernel = kernel.view(1, 1, self.kernel_size, 1)
        kernel = kernel.repeat(3, 1, 1, 1)
        # self.blur.weight.data = self.blur.weight.data.type(torch.float32)
        # self.blur.weight.data = self.blur.weight.data.to(self.blur.device())
        self.kernel = kernel/3
        self.blur.weight.data.copy_(kernel)

        # self.blur.weight.data = self.parameters(self.blur.weight.data)
        self.blur.weight.requires_grad = False

    def forward(self, x):
        self.kernel = self.kernel.to(x.device)
        self.blur = self.blur.to(x.device)
        self.blur.weight.data.copy_(self.kernel)
        x = self.blur(x)
        return x
def lerp(a, b, l):
  return (1 - l) * a + l * b
def rgb2lum(image):
  image = 0.27 * image[:, 0, :, :] + 0.67 * image[:, 1, :, :
                                                  ] + 0.06 * image[:, 2, :, :]
  return image.unsqueeze(1)
def tanh_range(l, r, initial=None):

  def get_activation(left, right, initial):

    def activation(x):
      if initial is not None:
        bias = torch.atanh(2 * (initial - left) / (right - left) - 1)
      else:
        bias = 0
      return tanh01(x + bias) * (right - left) + left

    return activation

  return get_activation(l, r, initial)
def tanh01(x):
  return torch.tanh(x) * 0.5 + 0.5
class DefogFilter:#Defog_param is in [Defog_range]
  def __init__(self):
    self.param_num = 1
    self.defog_range = (0.1, 1.0)
  def param_preprocess(self, start, param):
    param = param[:, start:self.param_num + start]
    return tanh_range(*self.defog_range)(param), start+self.param_num

  def __call__(self, img, param, start):
    param,end = self.param_preprocess(start, param)
    defog_A, IcA = genmask(img)
    tx = 1 - param.unsqueeze(-1).unsqueeze(-1)*IcA.unsqueeze(1)
    # tx = 1 - 0.5*IcA

    return ((img - defog_A)/torch.maximum(tx, torch.tensor([0.1]).to(img.device)) + defog_A), start+self.param_num
class ToneFilter:
  def __init__(self) -> None:
    self.param_num = 5
    self.tone_curve_range = (0.5, 2)
  def param_preprocess(self, start, param):
    param = param[:, start:self.param_num + start]
    param = tanh_range(*self.tone_curve_range)(param)
    return param, start+self.param_num
  def __call__(self, img, param, start):

    param,end = self.param_preprocess(start, param)
    tone_curve_sum = torch.sum(param, axis=1) + 1e-30
    total_image = img * 0
    for i in range(self.param_num):
      total_image += torch.clamp(img - 1.0 * i / self.param_num, 0, 1.0 / self.param_num) \
                     * param[:, i].reshape(param.size(0),1,1,1)
    # p_cons = [0.52, 0.53, 0.55, 1.9, 1.8, 1.7, 0.7, 0.6]
    # for i in range(self.cfg.curve_steps):
    #   total_image += tf.clip_by_value(img - 1.0 * i / self.cfg.curve_steps, 0, 1.0 / self.cfg.curve_steps) \
    #                  * p_cons[i]
    total_image *= self.param_num / tone_curve_sum.reshape(param.size(0),1,1,1)
    img = total_image
    return img, start+self.param_num
class WNBFilter:
  def __init__(self) -> None:
    self.param_num = 3
  def param_preprocess(self, start, param):
    param = param[:, start:self.param_num + start]
    return torch.sigmoid(param), start+self.param_num
  def __call__(self, img, param, start):
    param,end = self.param_preprocess(start, param)
    luminance = rgb2lum(img)
    return lerp(img, luminance, param.reshape(param.size(0), self.param_num, 1, 1)), start+self.param_num
class ContrastFilter:

  def __init__(self):
    self.short_name = 'Ct'
    self.param_num = 1
    
  def param_preprocess(self, start, param):
    param = param[:, start:self.param_num + start]
    return torch.tanh(param), start+self.param_num
  
  def __call__(self, img, param, start):
    param,end = self.param_preprocess(start, param)
    img_lum = rgb2lum(img)
    luminance = torch.minimum(torch.maximum(img_lum, torch.zeros_like(img_lum)), torch.ones_like(img_lum))
    contrast_lum = -torch.cos(math.pi * luminance) * 0.5 + 0.5
    contrast_image = img / (luminance + 1e-6) * contrast_lum
    return lerp(img, contrast_image, param.view(param.size(0), self.param_num, 1, 1)), start+self.param_num
class GammaFilter:  #gamma_param is in [-gamma_range, gamma_range]

  def __init__(self):
    self.gamma_range = 3
    self.param_num = 1
  def param_preprocess(self, start, param):
    param = param[:, start:self.param_num + start]
    log_gamma_range = math.log(self.gamma_range)
    return torch.exp(tanh_range(-log_gamma_range, log_gamma_range)(param)), start+self.param_num
  def __call__(self, img, param, start):
    param,end = self.param_preprocess(start, param)
    return torch.pow(torch.maximum(img, torch.Tensor([0.0001]).to(img.device)), param.reshape(param.size(0),1,1,1)), start+self.param_num
class UsmFilter:#Usm_param is in [Defog_range]

  def __init__(self):
    self.param_num = 1
    self.usm_range = (0.0, 5)
    self.kernel_size = 5
    self.sigma = 5
    self.gaussian_filter = GaussianBlur(self.kernel_size, self.sigma)

  def param_preprocess(self, start, param):
    param = param[:, start:self.param_num + start]
    return tanh_range(*self.usm_range)(param), start+self.param_num


  def __call__(self, img, param, start):
    param,end = self.param_preprocess(start, param)
    img_filted= self.gaussian_filter(img)
    # img_out = img
    img_out = (img - img_filted) * param.view(param.size(0),self.param_num,1,1) + img
    return img_out, start+self.param_num
class FilterCompose:
  def __init__(self) -> None:
    self.defog = DefogFilter()
    self.wb = WNBFilter()
    self.gm = GammaFilter()
    self.tone = ToneFilter()
    self.const = ContrastFilter()
    # self.usm = UsmFilter()
  def __call__(self,img,param,start=0):
    img,start = self.defog(img,param,start)
    img,start = self.wb(img,param,start)
    img,start = self.gm(img,param,start)
    img,start = self.tone(img,param,start)
    img,start = self.const(img,param,start)
    # img,start = self.usm(img,param,start)
    return img
# if __name__ == "__main__":
#
#   # m = Cnn_pp()
#   # image = np_to_tensor(cv2.imread("/home/liubo13145/lb/mmrotate/A8__1024__0___0.png"))
#   # res = m(image)
#   # print(res.shape)
#
#   m = Cnn_pp()
#   f = FilterCompose()
#   image = np_to_tensor(cv2.imread("/home/liubo13145/lb/mmrotate/A8__1024__0___0.png"))
#   # d = image
#   param = m(image)
#   # res = f(d, param)
#   # print(res.shape)
#   image = tensor_to_numpy(param)
#   cv2.imwrite("./yoloadp.png", image)