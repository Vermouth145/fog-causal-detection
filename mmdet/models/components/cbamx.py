from torch import nn
import torch
import torch.nn.functional as F
# from ..compont.gradient import DomainAdaptationModule
def guassian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    '''
    将源域数据和目标域数据转化为核矩阵，即上文中的K
    Params:
	    source: 源域数据（n * len(x))
	    target: 目标域数据（m * len(y))
	    kernel_mul:
	    kernel_num: 取不同高斯核的数量
	    fix_sigma: 不同高斯核的sigma值
	Return:
		sum(kernel_val): 多个核矩阵之和
    '''
    n_samples = int(source.size()[0])+int(target.size()[0])# 求矩阵的行数，一般source和target的尺度是一样的，这样便于计算
    total = torch.cat([source, target], dim=0)#将source,target按列方向合并
    #将total复制（n+m）份
    total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    #将total的每一行都复制成（n+m）行，即每个数据都扩展成（n+m）份
    total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    #求任意两个数据之间的和，得到的矩阵中坐标（i,j）代表total中第i行数据和第j行数据之间的l2 distance(i==j时为0）
    L2_distance = ((total0-total1)**2).sum(2)
    #调整高斯核函数的sigma值
    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.sum(L2_distance.data) / (n_samples**2-n_samples)
    #以fix_sigma为中值，以kernel_mul为倍数取kernel_num个bandwidth值（比如fix_sigma为1时，得到[0.25,0.5,1,2,4]
    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul**i) for i in range(kernel_num)]
    #高斯核函数的数学表达式
    kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
    #得到最终的核矩阵
    return sum(kernel_val)#/len(kernel_val)
 
def mmd_rbf(source, target, kernel_mul=2.0, kernel_num=10, fix_sigma=None):
    '''
    计算源域数据和目标域数据的MMD距离
    Params:
	    source: 源域数据（n * len(x))
	    target: 目标域数据（m * len(y))
	    kernel_mul:
	    kernel_num: 取不同高斯核的数量
	    fix_sigma: 不同高斯核的sigma值
	Return:
		loss: MMD loss
    '''
    batch_size = int(source.size()[0])#一般默认为源域和目标域的batchsize相同
    kernels = guassian_kernel(source, target,
        kernel_mul=kernel_mul, kernel_num=kernel_num, fix_sigma=fix_sigma)
    #根据式（3）将核矩阵分成4部分
    XX = kernels[:batch_size, :batch_size]
    YY = kernels[batch_size:, batch_size:]
    XY = kernels[:batch_size, batch_size:]
    YX = kernels[batch_size:, :batch_size]
    loss = torch.mean(XX + YY - XY -YX)
    return loss#因为一般都是n==m，所以L矩阵一般不加入计算


class ChannelAttentionModule(nn.Module):
    def __init__(self, c1, reduction=16):
        super(ChannelAttentionModule, self).__init__()
        mid_channel = c1 // reduction
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.shared_MLP = nn.Sequential(
            nn.Linear(in_features=c1, out_features=mid_channel),
            nn.ReLU(),
            nn.Linear(in_features=mid_channel, out_features=c1)
        )
        self.sigmoid = nn.Sigmoid()
        #self.act=SiLU()
    def forward(self, x):
        avgout = self.shared_MLP(self.avg_pool(x).view(x.size(0),-1)).unsqueeze(2).unsqueeze(3)
        maxout = self.shared_MLP(self.max_pool(x).view(x.size(0),-1)).unsqueeze(2).unsqueeze(3)
        return self.sigmoid(avgout + maxout)
        
class SpatialAttentionModule(nn.Module):
    def __init__(self):
        super(SpatialAttentionModule, self).__init__()
        self.conv2d = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=7, stride=1, padding=3) 
        #self.act=SiLU()
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avgout = torch.mean(x, dim=1, keepdim=True)
        maxout, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avgout, maxout], dim=1)
        out = self.sigmoid(self.conv2d(out))
        return out

class CBAMX(nn.Module):
    def __init__(self, c1,c2):
        super(CBAMX, self).__init__()
        self.channel_attention = ChannelAttentionModule(c1)
        self.spatial_attention = SpatialAttentionModule()
        self.channel_attention2 = ChannelAttentionModule(c2)
        self.spatial_attention2 = SpatialAttentionModule()

    def forward(self, x1,x2):
        cat1 = self.channel_attention(x1)
        cat2 = self.channel_attention2(x2)
        out2 = cat1 * x2
        out1 = cat2 * x1
        out1 = self.spatial_attention(out2) * out1
        out2 = self.spatial_attention2(out1) * out2

        return out1, out2
class CBAMVOID(nn.Module):
    def __init__(self):
        super(CBAMVOID, self).__init__()


    def forward(self, x1,x2,**kwargs):


        return x1, x2
# class CBAMX_DA(nn.Module):
#     def __init__(self, c1,c2):
#         super(CBAMX_DA, self).__init__()
#         self.channel_attention = ChannelAttentionModule(c1)
#         self.spatial_attention = SpatialAttentionModule()
#         self.channel_attention2 = ChannelAttentionModule(c2)
#         self.spatial_attention2 = SpatialAttentionModule()
#         self.da_resverse = DomainAdaptationModule(c1)
#         self.ad1 =    nn.AdaptiveAvgPool2d((1,1))
#         self.fl1 =    nn.Flatten(1)
#         self.dr1 =   nn.Dropout(p=0.5)
#         self.li1 =   nn.Linear(c1, c1)
#         self.ru1 =  nn.ReLU(inplace=True)
#         self.li2 = nn.Linear(c1, 2)
#         self.sig = nn.Sigmoid()
#         # self.classer = nn.Sequential(
#
#         # self.ad1 ,
#         # self.fl1,
#         # self.dr1,
#         # # self.li1 ,
#         # self.ru1 ,
#         # self.li2,
#         # self.sig
#
#         # )
#         # self.fear = nn.Sequential(
#         # self.ad1 ,
#         # self.fl1,
#         # self.dr1,
#         # self.li1 ,
#         # )
#     def forward(self, x1,x2,isTrain=True):
#         # if isTrain:
#         #     b = x1.shape[0]
#         #     class_res_x1 = self.classer(x1)
#         #     class_res_x2 = self.classer(x2)
#         #     class_loss1 = F.binary_cross_entropy(class_res_x1, \
#         #         torch.tensor([1,0]).float().to(class_res_x1.device).repeat(b).view(b,2))
#         #     class_loss2 = F.binary_cross_entropy(class_res_x2, \
#         #         torch.tensor([0,1]).float().to(class_res_x2.device).repeat(b).view(b,2))
#         #     class_loss = 0.1*(class_loss2 + class_loss1)
#         cat1 = self.channel_attention(x1)
#         cat2 = self.channel_attention2(x2)
#         out2 = cat1 * x2
#         out1 = cat2 * x1
#         out1 = self.spatial_attention(out2) * out1
#         out2 = self.spatial_attention2(out1) * out2
#         if isTrain:
#             # fear1 = self.fear(out1)
#             # fear2 = self.fear(out2)
#             # loss = mmd_rbf(fear1,fear2)
#             # loss = mmd_rbf(out1.flatten(1),out2.flatten(1))
#             loss = self.da_resverse([out1, out2],[{'is_source':True},{'is_source':False}])
#             # return out1, out2,loss+class_loss
#             return out1, out2,loss
#         return out1, out2
class CBAMX_DEEP(nn.Module):
    def __init__(self, c1,c2):
        super(CBAMX_DEEP, self).__init__()
        self.channel_attention = ChannelAttentionModule(c1)
        self.spatial_attention = SpatialAttentionModule()
        self.channel_attention2 = ChannelAttentionModule(c2)
        self.spatial_attention2 = SpatialAttentionModule()
        # self.da_resverse = DomainAdaptationModule(c1)
        # self.ad1 =    nn.AdaptiveAvgPool2d((1,1))
        # self.fl1 =    nn.Flatten(1)
        # self.dr1 =   nn.Dropout(p=0.5)
        # self.li1 =   nn.Linear(c1, c1)
        # self.ru1 =  nn.ReLU(inplace=True)
        # self.li2 = nn.Linear(c1, 9)
        # self.sig = nn.Sigmoid()
        # self.classer = nn.Sequential(
            
        # self.ad1 ,
        # self.fl1,
        # self.dr1,
        # self.li1 ,
        # self.ru1 ,
        # self.li2,
        # self.sig
            
        # )
        # self.fear = nn.Sequential(
        # self.ad1 ,
        # self.fl1,
        # self.dr1,
        # self.li1 ,
        # )
    def forward(self, x1,x2,isTrain=True,deeps=None):
        # if isTrain:
        #     b = x1.shape[0]
            
        #     class_res_x2 = self.classer(x2)
            
        #     target = torch.zeros_like(class_res_x2)
        #     deeps = deeps.view(b,1)-1
        #     for i in range(b):
        #         target[i, deeps[i]] = 1
        #     target = target.float().to(class_res_x2.device)
        #     softmax = torch.nn.functional.softmax(class_res_x2, dim=1)
        #     softmax_cu = torch.cumsum(softmax,1)
        #     target_cu = torch.cumsum(target,1)
        #     loss = torch.sqrt(torch.mean(torch.square(target_cu-softmax_cu),dim=1)).mean()
        cat1 = self.channel_attention(x1)
        cat2 = self.channel_attention2(x2)
        out2 = cat1 * x2
        out1 = cat2 * x1
        out1 = self.spatial_attention(out2) * out1
        out2 = self.spatial_attention2(out1) * out2
        # if isTrain:
        #     score_list = torch.tensor([i for i in range(1,10)]).to(out1.device).repeat(b).view(b,-1)
        #     qam_att= (score_list*target).sum(1)/9
        #     # fear1 = self.fear(out1)
        #     # fear2 = self.fear(out2)
        #     # loss = mmd_rbf(fear1,fear2)
        #     # loss = mmd_rbf(out1.flatten(1),out2.flatten(1))
        #     loss = self.da_resverse([out1, out2],[{'is_source':True},{'is_source':False}])
        #     # return out1, out2,loss+class_loss
            # return out1*(1-qam_att), out2*qam_att
        return out1, out2
  
if __name__ == "__main__":
    model = CBAMX_DA(2048,2048)
    x1 = torch.randn(2,2048,128,128)
    x2 = torch.randn(2,2048,128,128)
    model(x1,x2)
    # loss = mmd_rbf(x1.flatten(1),x2.flatten(1))
    # print(loss)


