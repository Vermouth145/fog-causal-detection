import torch
from torch import nn
import torch.nn
import torch.nn.functional as F
import cv2
import numpy as np
# from .bgnet import EFM
def feature_map_channel(features,img_path,save_dir = 'work_dirs/feature_map',name = 'noresbnsie2ltft_'):
	# 随便定义a,b,c,d去取对应的特征层，把通道数变换到最后一个维度，将计算的环境剥离由GPU变成CPU，tensor变为numpy
    a = torch.squeeze(features[0][:1, :, :, :], dim=0).permute(1, 2, 0).detach().cpu().numpy()
    b = torch.squeeze(features[1][:1, :, :, :], dim=0).permute(1, 2, 0).detach().cpu().numpy()
    c = torch.squeeze(features[2][:1, :, :, :], dim=0).permute(1, 2, 0).detach().cpu().numpy()
    d = torch.squeeze(features[3][:1, :, :, :], dim=0).permute(1, 2, 0).detach().cpu().numpy()
    img = cv2.imread(img_path)
    for j,x in enumerate([d]):
    				# x.shape[-1]：表示所有通道数，不想可视化这么多，可以自己写对应的数量
        for i in range(x.shape[-1]): 
            heatmap = x[:, :, i]
            # heatmap = np.maximum(heatmap, 0) #一个通道应该不用归一化了
            # heatmap /= np.max(heatmap)
            heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))  # 将热力图的大小调整为与原始图像相同
            heatmap0 = np.uint8(255 * heatmap)  # 将热力图转换为RGB格式,0-255,heatmap0显示红色为关注区域，如果用heatmap则蓝色是关注区域
            heatmap = cv2.applyColorMap(heatmap0, cv2.COLORMAP_JET)  
            superimposed_img = heatmap * 0.4 + img  # 将热力图应用于原始图像
            # plt.figure()  # 展示
            # plt.title(str(j))
            # plt.imshow(heatmap0) #, cmap='gray'
            # # plt.savefig(os.path.join(save_dir,  name+str(j)+str(i) + '.png'))
            # plt.close()
            cv2.imwrite(os.path.join(save_dir, name + str(j)+str(i) + '.png'), superimposed_img)

def featuremap_2_heatmap1(feature_map):
    assert isinstance(feature_map, torch.Tensor)
    feature_map = feature_map.detach()
    # heatmap = feature_map[:,0,:,:]*0    #
    heatmap = feature_map[:1, 0, :, :] * 0 #取一张图片,初始化为0
    for c in range(feature_map.shape[1]):   # 按通道
        heatmap+=feature_map[:1,c,:,:]      # 像素值相加[1,H,W]
    heatmap = heatmap.cpu().numpy()    #因为数据原来是在GPU上的
    heatmap = np.mean(heatmap, axis=0) #计算像素点的平均值,会下降一维度[H,W]

    heatmap = np.maximum(heatmap, 0)  #返回大于0的数[H,W]
    heatmap /= np.max(heatmap)      #/最大值来设置透明度0-1,[H,W]
    #heatmaps.append(heatmap)

    return heatmap
import os
def draw_feature_map1(features, img_path, save_dir = './work_dirs/feature_map/',name = None):
    '''
    :param features: 特征层。可以是单层，也可以是一个多层的列表
    :param img_path: 测试图像的文件路径
    :param save_dir: 保存生成图像的文件夹
    :return:
    '''
    img = cv2.imread(img_path)      #读取文件路径
    i=0
    if isinstance(features,torch.Tensor):   # 如果是单层
        features = [features]       # 转为列表
    for featuremap in features:     # 循环遍历
        heatmap = featuremap_2_heatmap1(featuremap)	#主要是这个，就是取特征层整个的求和然后平均，归一化
        heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))  # 将热力图的大小调整为与原始图像相同
        heatmap0 = np.uint8(255 * heatmap)  # 将热力图转换为RGB格式,0-255,heatmap0显示红色为关注区域，如果用heatmap则蓝色是关注区域
        heatmap = cv2.applyColorMap(heatmap0, cv2.COLORMAP_JET)  # 将热力图应用于原始图像
        superimposed_img = heatmap * 0.4 + img  # 这里的0.4是热力图强度因子
        # superimposed_img = heatmap * 0.4 + img  # 这里的0.4是热力图强度因子
        # plt.imshow(heatmap0)  # ,cmap='gray' ，这里展示下可视化的像素值
        # # plt.imshow(superimposed_img)  # ,cmap='gray'
        # plt.close()	#关掉展示的图片
        # 下面是用opencv查看图片的
        # cv2.imshow("1",superimposed_img)
        # cv2.waitKey(0)     #这里通过安键盘取消显示继续运行。
        # cv2.destroyAllWindows()
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        file_name = os.path.basename(img_path)
        cv2.imwrite(os.path.join(save_dir, file_name), superimposed_img) #superimposed_img：保存的是叠加在原图上的图，也可以保存过程中其他的自己看看
        # print(os.path.join(save_dir, name + str(i) + '.png'))
        # print(os.path.join(save_dir, name + str(i) + '.png'))
        i = i + 1
def vis(outs):
    featmap = outs[0]
    # print(outs.shape)
    # print(featmap.shape)
    # sum_channel_featmap = torch.sum(featmap, dim=(1, 2))
    # _, indices = torch.topk(sum_channel_featmap, 111)
    # feat_map = featmap[indices]
    feat_map = torch.mean(featmap.relu(), dim=0)
    # h, w = feat_map.shape
    norm_img = np.zeros(feat_map.shape)
    norm_img = cv2.normalize(feat_map.detach().cpu().numpy(), norm_img, 0, 255, cv2.NORM_MINMAX)
    norm_img = np.asarray(norm_img, dtype=np.uint8)

    # img = vis.draw_featmap(outs[0][0], channel_reduction='squeeze_mean')
    # vis.show(img)
    # img = np.ones((h, w, 3), dtype=np.uint8)
    # for j in range(h):
    #     for k in range(w):
    #         if norm_img[j, k] > 0:
    #             img[j, k, 0] = 139
    #             img[j, k, 1] = 0
    #             img[j, k, 2] = 0
    #         else:
    #             img[j, k, 0] = 79
    #             img[j, k, 1] = 165
    #             img[j, k, 2] = 255
    # norm_img = cv2.resize(norm_img, 256,256   )
    norm_img = cv2.applyColorMap(norm_img, cv2.COLORMAP_JET)
    # heat_img = cv2.cvtColor(norm_img , cv2.COLOR_BGR2RGB)
    cv2.imwrite("aaaaaaa6.jpg", norm_img)

from math import log
class ConvBNR(nn.Module):
    def __init__(self, inplanes, planes, kernel_size=3, stride=1, dilation=1, bias=False):
        super(ConvBNR, self).__init__()

        self.block = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size, stride=stride, padding=dilation, dilation=dilation, bias=bias),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)
class Conv1BNR(nn.Module):
    def __init__(self, inplanes, planes, kernel_size=3, stride=1, dilation=1, bias=False):
        super(Conv1BNR, self).__init__()

        self.block = nn.Sequential(
            nn.Conv1d(inplanes, planes, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm1d(planes),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        b,c,w,h = x.shape
        x = self.block(x.squeeze(-1).squeeze(-2))
        x = x.view(b,c,w,h)
        return x
class Conv1x1(nn.Module):
    def __init__(self, inplanes, planes):
        super(Conv1x1, self).__init__()
        self.conv = nn.Conv2d(inplanes, planes, 1)
        self.bn = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)

        return x
class FogFus(nn.Module):
    def __init__(self, him_w, him_h, input_cannel, dim_cannel):
        super(FogFus, self).__init__()
        self.avg_pool1 = nn.AdaptiveAvgPool2d((1,him_h))
        self.avg_pool2 = nn.AdaptiveAvgPool2d((him_w, 1))
        self.bnr1 = ConvBNR(input_cannel, dim_cannel, 1)
        self.conv1 = Conv1x1(dim_cannel, input_cannel)
        self.conv2 = Conv1x1(dim_cannel, input_cannel)

    def forward(self, x_h, x_dh):
        w, h = x_h.shape[-2:]
        y1 = x_h + x_dh
        y2 = torch.cat([self.avg_pool1(y1), self.avg_pool2(y1).permute(0,1,3,2)], -1)
        y3 = self.bnr1(y2)
        
        sp = torch.split(y3, w, dim=-1)
        sph = sp[0]
        spw = sp[1].permute(0,1,3,2)
        att = torch.sigmoid(torch.matmul(self.conv2(spw), self.conv1(sph) )) 
        res = att * x_h + (1-att) * x_dh
        return res
class FogFusC(nn.Module):
    def __init__(self):
        super(FogFusC, self).__init__()
        self.bnr1 = ConvBNR(3*2, 3, 3)

    def forward(self, x_h, x_dh):

        y2 = torch.cat([x_h, x_dh], 1)
        y3 = self.bnr1(y2)
        
        return y3      
class FogFusJiaocha(nn.Module):
    #交叉方案
    def __init__(self, him_w, him_h, input_cannel):
        super(FogFusJiaocha, self).__init__()
        self.avg_poold1 = nn.AdaptiveAvgPool2d((1,him_h))
        self.avg_poold2 = nn.AdaptiveAvgPool2d((him_w, 1))
        self.avg_poolh1 = nn.AdaptiveAvgPool2d((1,him_h))
        self.avg_poolh2 = nn.AdaptiveAvgPool2d((him_w, 1))
        self.bnrd1 = Conv1BNR(input_cannel, input_cannel, 1)
        self.bnrh1 = Conv1BNR(input_cannel, input_cannel, 1)

    def forward(self, x_h, x_d):
        w, h = x_h.shape[-2:]
        
        
        y2h = torch.cat([self.avg_poolh1(x_h), self.avg_poolh2(x_h).permute(0,1,3,2)], -1)
        y3h = self.bnrh1(y2h)
        # sph = torch.split(y3h, w, dim=-1)
        sphh = y3h[:,:,:,:w]
        spwh = y3h[:,:,:,w:].permute(0,1,3,2)
        atth = torch.sigmoid(torch.matmul(spwh, sphh) )
        
        
        y2d = torch.cat([self.avg_poold1(x_d), self.avg_poold2(x_d).permute(0,1,3,2)], -1)
        y3d = self.bnrd1(y2d)
        # spd = torch.split(y3d, w, dim=-1)
        sphd = y3d[:,:,:,:w]
        spwd = y3d[:,:,:,w:].permute(0,1,3,2)
        attd = torch.sigmoid(torch.matmul(spwd, sphd) )
        res = attd*x_h + atth*x_d
        return res 
class FogFusD(nn.Module):
    #过backbone后再卷积
    def __init__(self, input_cannel):
        super(FogFusD, self).__init__()
        self.bnr1 = ConvBNR(input_cannel*2, input_cannel, 3)

    def forward(self, x_h, x_dh):

        y2 = torch.cat([x_h, x_dh], 1)
        y3 = self.bnr1(y2)
        return y3
class FogFusAdd(nn.Module):
    #过backbone后再卷积
    def __init__(self):
        super(FogFusAdd, self).__init__()


    def forward(self, x_h, x_dh):

        y2 = 0.5*x_h + 0.5*x_dh
        
        return y2
class FogFusEFM(nn.Module):
    def __init__(self, channel):
        super(FogFusEFM, self).__init__()
        t = int(abs((log(channel, 2) + 1) / 2))
        k = t if t % 2 else t + 1
        self.conv2d = ConvBNR(channel, channel, 3)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1d = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x_dh, x_h, att, img_metas=None, idx=None):
        if x_dh.size() != att.size():
            att = F.interpolate(att, x_dh.size()[2:], mode='bilinear', align_corners=False)
        # x = x_h
        # x = x_dh
        # x = x_h  +  x_dh
  
        
        x = x_h * att + (1-att)* x_dh
        # print(x.shape)
        # vis(x)
        x = self.conv2d(x)
        wei = self.avg_pool(x)
        wei = self.conv1d(wei.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        wei = self.sigmoid(wei)
        x = x * wei
        # if idx==2:
        #      draw_feature_map1(x, img_metas[0]['filename'],name='inputs_',save_dir = './work_dirs/feature_map/')
        return x
class FogFriend(nn.Module):
    def __init__(self, cannel):
        super(FogFriend, self).__init__()
        self.cannel = cannel
        # self.shape = shape
        self.conv2d = nn.Sequential(
            nn.Conv2d(cannel, cannel//2, 1),
            nn.BatchNorm2d(cannel//2),
            nn.ReLU()
        )
        self.conv2d_sp1 = nn.Conv2d(cannel//2, cannel, 1)
        self.conv2d_sp2 = nn.Conv2d(cannel//2, cannel, 1)
        self.conv2d_fuse = nn.Sequential(
            nn.Conv2d(3*cannel, cannel, 3, padding=1),
            nn.BatchNorm2d(cannel),
            nn.ReLU()
        )

    def forward(self, x_dh, x_h):
        B, C, H, W = x_dh.shape
        avg_pool = nn.AdaptiveAvgPool2d((1, W))
        avg_pool2 = nn.AdaptiveAvgPool2d((H, 1))
        add1 = x_dh+x_h
        g1 = avg_pool(add1).flatten(2)
        g2 = avg_pool2(add1).flatten(2)
        
        cat1 = self.conv2d(torch.cat((g1, g2), 2).unsqueeze(-1)).flatten(2)
        
        sp = torch.split(cat1, [W, H], dim=-1)
        cat1_split1 = sp[0].unsqueeze(-2)
        cat1_split2 = sp[1].unsqueeze(-1)
        sp1 = self.conv2d_sp1(cat1_split1)
        sp2 = self.conv2d_sp2(cat1_split2)
        fuse = torch.sigmoid((sp2@sp1))
        add2 = x_h*fuse + (1-fuse)*x_dh
        
        return self.conv2d_fuse(torch.cat([x_dh, x_h, add2], 1))


class BADehaze(nn.Module):
    def __init__(self):
        super(BADehaze, self).__init__()
        self.b = 1
        self.initial_conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.ReLU(inplace=True)
        )

        self.column1 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.ReLU(inplace=True)
        )

        self.column2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=2, dilation=2),
            nn.ReLU(inplace=True)
        )

        self.column3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=2, dilation=2),
            nn.ReLU(inplace=True)
        )

        self.agg_conv = nn.Sequential(
            nn.Conv2d(64 * 3, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, kernel_size=1, stride=1, padding=0, dilation=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x_tmp = self.initial_conv(x)
        x1 = self.column1(x_tmp)
        x2 = self.column2(x_tmp)
        x3 = self.column3(x_tmp)
        x_cat = torch.cat([x1, x2, x3], dim=1)
        w = self.agg_conv(x_cat)

        output = w * x - w + self.b

        return output
        
        
        
        
if __name__ == "__main__":
    los = torch.nn.KLDivLoss()
    avg_pool = nn.AdaptiveAvgPool2d((1, 1))
    x1 = torch.randn(1,12,12,12).to("cuda")
    x2 = torch.randn(1,12,12,12).to("cuda")
    
    res = avg_pool(x1)*torch.log(avg_pool(x1)/(avg_pool(x2)+0.001))
    # res2 = los(avg_pool(x2),avg_pool(x1))
    print(res.sum())
