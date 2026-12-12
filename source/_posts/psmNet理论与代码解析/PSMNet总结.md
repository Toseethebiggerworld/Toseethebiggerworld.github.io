---

---
---
title: PSMNet总结
date: 2026-12-12 00:00:00
permalink: /2026/12/12/PSMNet总结/
tags:
  - 学习笔记 立体匹配
categories:
  - 技术
---

# 1写在前面的话

使用空间金字塔SSP和3DCNN沙漏（hourglass）模型，充分利用上下文信息，进行视差预测端到端的深度学习网络，属于3DCNN时代极具代表性的论文。

这篇文章是2018年的CVPR，现在看似乎比较平常，但是现在很多复杂的网络仍在使用其中的一些内容，例如foundation stereo。

# 2网络部分

参考表1和图1
![Table1](./Table1.png)
## 2.1网络细节

### PSMNet 网络结构表

| Name                           | Layer setting                                                                          | Output dimension                                                      | 操作说明                                                      |
| ------------------------------ | -------------------------------------------------------------------------------------- | --------------------------------------------------------------------- | --------------------------------------------------------- |
| **input**                      |                                                                                        | $(H \times W \times 3)$                                               | 输入左右两张彩色双目图像。                                             |
| **CNN**                        |                                                                                        |                                                                       | **（特征提取模块：左右图像共享权重）**                                     |
| conv0\_1                       | $(3 \times 3, 32)$                                                                     | $(\frac{1}{2}H \times \frac{1}{2}W \times 32)$                        | 3x3卷积，32个通道，**步长2**（进行第一次降采样，长宽减半），提取浅层特征。                |
| conv0\_2                       | $(3 \times 3, 32)$                                                                     | $(\frac{1}{2}H \times \frac{1}{2}W \times 32)$                        | 3x3卷积，32通道，步长1，保持尺寸不变，加深特征提取。                             |
| conv0\_3                       | $(3 \times 3, 32)$                                                                     | $(\frac{1}{2}H \times \frac{1}{2}W \times 32)$                        | 3x3卷积，32通道，步长1，保持尺寸不变。                                    |
| conv1\_x                       | $(\begin{bmatrix} 3 \times 3, 32 \ 3 \times 3, 32 \end{bmatrix} \times 3)$             | $(\frac{1}{2}H \times \frac{1}{2}W \times 32)$                        | 包含3个残差块（每个残差块内有两个3x3卷积），通道数保持32。                          |
| conv2\_x                       | $(\begin{bmatrix} 3 \times 3, 64 \ 3 \times 3, 64 \end{bmatrix} \times 16)$            | $(\frac{1}{4}H \times \frac{1}{4}W \times 64)$                        | 包含16个残差块。**第一个块步长为2**（进行第二次降采样，长宽减半），通道数翻倍至64。            |
| conv3\_x                       | $(\begin{bmatrix} 3 \times 3, 128 \ 3 \times 3, 128 \end{bmatrix} \times 3)$, dila = 2 | $(\frac{1}{4}H \times \frac{1}{4}W \times 128)$                       | 包含3个残差块，通道数翻倍至128，使用**膨胀率=2的空洞卷积**扩大感受野，尺寸不变。             |
| conv4\_x                       | $(\begin{bmatrix} 3 \times 3, 128 \ 3 \times 3, 128 \end{bmatrix} \times 3)$, dila = 4 | $(\frac{1}{4}H \times \frac{1}{4}W \times 128)$                       | 包含3个残差块，使用**膨胀率=4的空洞卷积**进一步扩大感受野，尺寸不变。                    |
| **SPP module**                 |                                                                                        |                                                                       | **（空间金字塔池化模块：聚合多尺度全局上下文）**                                |
| branch\_1                      | 64 × 64 avg. pool 3 × 3, 32 bilinear interpolation                                     | $(\frac{1}{4}H \times \frac{1}{4}W \times 32)$                        | 将特征图切分为64x64的网格做全局平均池化，通过3x3卷积降维至32通道，再双线性插值放大回原尺寸。       |
| branch\_2                      | 32 × 32 avg. pool 3 × 3, 32 bilinear interpolation                                     | $(\frac{1}{4}H \times \frac{1}{4}W \times 32)$                        | 同上操作，网格尺度为32x32。                                          |
| branch\_3                      | 16 × 16 avg. pool 3 × 3, 32 bilinear interpolation                                     | $(\frac{1}{4}H \times \frac{1}{4}W \times 32)$                        | 同上操作，网格尺度为16x16。                                          |
| branch\_4                      | 8 × 8 avg. pool 3 × 3, 32 bilinear interpolation                                       | $(\frac{1}{4}H \times \frac{1}{4}W \times 32)$                        | 同上操作，网格尺度为8x8。                                            |
| concat\[...]                   | concat\[conv2\_16, conv4\_3, branch\_1, branch\_2, branch\_3, branch\_4]               | $(\frac{1}{4}H \times \frac{1}{4}W \times 320)$                       | 将之前 CNN 的中层特征和四个 SPP 分支的特征在通道维度拼接（64+128+32\*4=320）。      |
| fusion                         | 3 × 3, 128 1 × 1, 32                                                                   | $(\frac{1}{4}H \times \frac{1}{4}W \times 32)$                        | 经过 3x3 和 1x1 卷积进行特征融合，降维至 32 通道。                          |
| **Cost volume**                |                                                                                        |                                                                       | **（构建代价体积：寻找左右视图的匹配关系）**                                  |
| Concat left and shifted right  |                                                                                        | $(\frac{1}{4}D \times \frac{1}{4}H \times \frac{1}{4}W \times 64)$    | 在视差维度 (D) 上，将左图特征与平移后的右图特征拼接，形成 4D 代价体积（通道数 32+32=64）。    |
| **3D CNN (stacked hourglass)** |                                                                                        |                                                                       | **（3D卷积模块：沿空间和视差维度进行正则化/特征聚合）**                           |
| 3Dconv0                        | $(3 \times 3 \times 3, 32)$ $(3 \times 3 \times 3, 32)$                                | $(\frac{1}{4}D \times \frac{1}{4}H \times \frac{1}{4}W \times 32)$    | 使用 3D 卷积初步处理代价体积。                                         |
| 3Dconv1                        | $(\begin{bmatrix} 3 \times 3 \times 3, 32 \ 3 \times 3 \times 3, 32 \end{bmatrix})$    | $(\frac{1}{4}D \times \frac{1}{4}H \times \frac{1}{4}W \times 32)$    | 经过一个 3D 残差块。                                              |
| 3Dstack1\_1                    | $(3 \times 3 \times 3, 64)$ $(3 \times 3 \times 3, 64)$                                | $(\frac{1}{8}D \times \frac{1}{8}H \times \frac{1}{8}W \times 64)$    | 第一个 Hourglass 编码阶段：**进行下采样**（尺寸减半），通道数翻倍。                 |
| 3Dstack1\_2                    | $(3 \times 3 \times 3, 64)$ $(3 \times 3 \times 3, 64)$                                | $(\frac{1}{16}D \times \frac{1}{16}H \times \frac{1}{16}W \times 64)$ | 继续下采样至原来的 1/4 尺寸。                                         |
| 3Dstack1\_3                    | deconv $(3 \times 3 \times 3, 64)$ add 3Dstack1\_1                                     | $(\frac{1}{8}D \times \frac{1}{8}H \times \frac{1}{8}W \times 64)$    | 第一个 Hourglass 解码阶段：3D反卷积**上采样**，并加上跳跃连接（add 3Dstack1\_1）。 |
| 3Dstack1\_4                    | deconv $(3 \times 3 \times 3, 32)$ add 3Dconv1                                         | $(\frac{1}{4}D \times \frac{1}{4}H \times \frac{1}{4}W \times 32)$    | 继续上采样恢复原尺寸，并加上跳跃连接（add 3Dconv1）。                          |
| 3Dstack2\_1                    | $(3 \times 3 \times 3, 64)$ $(3 \times 3 \times 3, 64)$ add 3Dstack1\_3                | $(\frac{1}{8}D \times \frac{1}{8}H \times \frac{1}{8}W \times 64)$    | 第二个 Hourglass 的编码阶段：下采样，并融合前一个 Hourglass 的特征。             |
| 3Dstack2\_2                    | $(3 \times 3 \times 3, 64)$ $(3 \times 3 \times 3, 64)$                                | $(\frac{1}{16}D \times \frac{1}{16}H \times \frac{1}{16}W \times 64)$ | 继续下采样。                                                    |
| 3Dstack2\_3                    | deconv $(3 \times 3 \times 3, 64)$ add 3Dstack1\_1                                     | $(\frac{1}{8}D \times \frac{1}{8}H \times \frac{1}{8}W \times 64)$    | 第二个 Hourglass 的解码阶段：上采样并加上跳跃连接。                           |
| 3Dstack2\_4                    | deconv $(3 \times 3 \times 3, 32)$ add 3Dconv1                                         | $(\frac{1}{4}D \times \frac{1}{4}H \times \frac{1}{4}W \times 32)$    | 继续上采样恢复原尺寸并加上跳跃连接。                                        |
| 3Dstack3\_1                    | $(3 \times 3 \times 3, 64)$ $(3 \times 3 \times 3, 64)$ add 3Dstack2\_3                | $(\frac{1}{8}D \times \frac{1}{8}H \times \frac{1}{8}W \times 64)$    | 第三个 Hourglass 的编码阶段：下采样，融合前一个 Hourglass 的特征。              |
| 3Dstack3\_2                    | $(3 \times 3 \times 3, 64)$ $(3 \times 3 \times 3, 64)$                                | $(\frac{1}{16}D \times \frac{1}{16}H \times \frac{1}{16}W \times 64)$ | 继续下采样。                                                    |
| 3Dstack3\_3                    | deconv $(3 \times 3 \times 3, 64)$ add 3Dstack1\_1                                     | $(\frac{1}{8}D \times \frac{1}{8}H \times \frac{1}{8}W \times 64)$    | 第三个 Hourglass 的解码阶段：上采样并加上跳跃连接。                           |
| 3Dstack3\_4                    | deconv $(3 \times 3 \times 3, 32)$ add 3Dconv1                                         | $(\frac{1}{4}D \times \frac{1}{4}H \times \frac{1}{4}W \times 32)$    | 继续上采样恢复原尺寸并加上跳跃连接。                                        |
| **output\_1**                  | $(3 \times 3 \times 3, 32)$ $(3 \times 3 \times 3, 1)$                                 | $(\frac{1}{4}D \times \frac{1}{4}H \times \frac{1}{4}W \times 1)$     | 第一个 Hourglass 的输出层：利用 1 通道的 3D 卷积输出初始的代价体积（中间监督）。         |
| **output\_2**                  | $(3 \times 3 \times 3, 32)$ $(3 \times 3 \times 3, 1)$ add output\_1                   | $(\frac{1}{4}D \times \frac{1}{4}H \times \frac{1}{4}W \times 1)$     | 第二个 Hourglass 的输出层：输出并累加（add）前一个输出。                       |
| **output\_3**                  | $(3 \times 3 \times 3, 32)$ $(3 \times 3 \times 3, 1)$ add output\_2                   | $(\frac{1}{4}D \times \frac{1}{4}H \times \frac{1}{4}W \times 1)$     | 第三个 Hourglass 的输出层：输出并累加（add）前一个输出。                       |
| 3 output                       | \[output\_1, output\_2, output\_3]                                                     |                                                                       | 提取三个输出用于计算损失函数（训练时），测试时只用 output\_3。                      |
| upsampling                     | Bilinear interpolation                                                                 | $(D \times H \times W)$                                               | **双线性插值上采样**：将尺寸恢复到原始图像大小。                                |
| Disparity Regression           |                                                                                        | $(H \times W)$                                                        | **视差回归**：沿视差维度 (D) 做 Softmax，加权求和计算出最终的连续视差图。             |


***

*   **残差块（Residual block）**：表格中的 `[3x3, 32; 3x3, 32]` 这种方括号形式，代表了一个残差块内部的连续卷积操作，后面的 `×3` 或 `×16` 代表连续堆叠的块数。
*   **下采样（Downsampling）**：表格中 (1/4H) 变 (1/8H) 的地方，是通过将 3D 卷积的步长（stride）设置为 2 来实现的。
*   **跳跃连接（Skip connection）**：表格里的 `add xxx` 操作，借鉴了 U-Net/Hourglass 的精髓，将编码器（下采样前）的特征直接加到解码器（上采样后）的特征上，能更好地保留细节和恢复分辨率。

### 2.1.2CNN模块

这里主要通过普通卷积和空洞卷积进行特征计算。

$3\times 3,32:$表示32通道的3\*3卷积核。

$ \begin{bmatrix} 3 \times 3, 32 \ 3 \times 3, 32 \end{bmatrix} \times 3$: 表示包含3个残差块（每个残差块内有两个3x3卷积），通道数保持32。

### 2.1.2 SPP模块

这里主要是对cnn的特征图进行池化（下采样），然后把不同维度的特征拼接到一起做卷积融合。

### 2.1.3 3DCNN模块

左右目特征计算完成之后，构建4D代价体height×width×disparity×feature size。然后执行3DCNN。

这里主要是由三个沙漏（hourglass）3Dstack1、3Dstack2、3Dstack3堆叠而成的。首先来看一下什么是沙漏，以3Dstack1为例：3Dstack1\_1,3Dstack1\_2先进行卷积，从高分辨率特征图得到低分辨率特征图，3Dstack1\_3,3Dstack1\_4再进行转置卷积上采样，并且3Dstack1\_3,3Dstack1\_4还要叠加之前相同分辨率的特征图，从而构成分辨率从高到低再到高的沙漏形状。每个沙漏子模块都会输出一个特征图称为3 output \[output\_1, output\_2, output\_3].

### 2.1.4 视差估计

这里会对3 output \[output\_1, output\_2, output\_3]特征图分别上采样到原始分辨率，然后进行原始分辨率的视差回归。

## 2.2视差回归

我们采用 \[13] 中提出的视差回归来估计连续的视差图。每个视差 \$d\$ 的概率，由预测代价 \$ c\_d\$ 经 softmax 操作 \$\sigma(\cdot)\$ 计算得到。预测视差 \$\hat{d}\$ 的计算方式为：以各视差的概率为权重，对所有视差 \$d\$ 加权求和，即  

$$
\hat{d} = \sum_{d=0}^{D_{max}} d \times \sigma(-c_d). \tag{1}  
$$

也就是所有视差的权重乘以视差求和得到最终的视差值。正如 \[13] 所报告的，上述视差回归比基于分类的立体匹配方法更为稳健。注意，该式与 \[1] 中引入的公式类似，在 \[1] 中它被称为软注意力（soft attention）机制。

## 2.3 损失函数

由于采用了视差回归，我们使用 smooth $L_1$ 损失函数来训练所提出的 PSMNet。与 $L_2$ 损失相比，smooth $L_1$ 损失因其鲁棒性和对离群点（outliers）的低敏感性，被广泛用于目标检测中的边界框回归 \[7]。PSMNet 的损失函数定义为

$$
L(d, \hat{d}) = \frac{1}{N}\sum_{i=1}^{N} \text{smooth}_{L_1}(d_i - \hat{d}_i), \tag{2}
$$

其中

$$
\text{smooth}_{L_1}(x) =
\begin{cases}
0.5x^2, & \text{若 } |x| < 1 \\[4pt]
|x| - 0.5, & \text{否则}
\end{cases}
$$

这里 $N$ 是带标签像素的数量，$d$ 是真值视差，$\hat{d}$ 是预测视差。

# 3实验部分

# 4代码解析

我们根据main函数找到Class PSMNet，废话少说先看一下forward，了解整个流程:

```python
def forward(self, left, right):

        # 第一步：CNN+SSP 共享权重，同时获取左右目图像的特征，左目为参考图像，右目为目标图像

        # 这里的维度为B*C*H/4*W/4，B为batch_size，C为特征图通道数，H为图像高度，W为图像宽度

        refimg_fea     = self.feature_extraction(left)

        targetimg_fea  = self.feature_extraction(right)

        C = refimg_fea.size()[1]

        # 第二步：构建代价体积，代价体积的大小为B*2C*D/4*H/4*W/4，初值为0

        # 其中B为batch_size，C为特征图通道数，D为最大视差，H为图像高度，W为图像宽度

        cost = Variable(torch.FloatTensor(refimg_fea.size()[0], refimg_fea.size()[1]*2, self.maxdisp//4,  refimg_fea.size()[2],  refimg_fea.size()[3]).zero_()).cuda()

        # 第三步：利用左右目填充代价体，其实这里就是视差空间，但是下面的循环有点抽象

        # 首先明确三个张量的维度：

        """

        cost:          [B, 2C, D/4, H/4, W/4]

        refimg_fea:    [B, C,    H/4, W/4]

        targetimg_fea: [B, C,    H/4, W/4]

        """

        # 其次明确这里的代价体cost的维度：[batch, channel, disparity, y, x]

        # 也就是先访问d，再访问y，再访问x.

        # sgm 最常见的就是行优先，先访问y（H），即同一行，然后每一行每个像素访问x(W)，最后访问d.

        # sgm 也可以先访问x（W）,即同一列，然后每一列每个像素访问y(H)，最后访问d.

  

        # 二者其实等价的，只不过sgm第一种更符合视差的物理直觉，下面来看一下代码

        for i in range(self.maxdisp//4):#i 表示视差层

            if i > 0 :

            """

            先把cost看成一叠“视差平面”。循环每次固定一个i，往第i个平面里放左右特征。

            cost[:, :C, i, :,i:]   # 这里的cost[:, :C, i, :,i:]表示代价体中第i个视差层的左目特征图，大小为[B, C, H/4, W/4-i]

            refimg_fea[:,:,:,i:]   # 这里的refimg_fea[:,:,:,i:]表示左目特征图中从第i个像素开始的部分，大小为[B, C, H/4, W/4-i]

            targetimg_fea[:,:,:,:-i] # 这里的targetimg_fea[:,:,:,:-i]表示右目特征图中从第0个像素到倒数第i个像素的部分，大小为[B, C, H/4, W/4-i]

            注意：这里refimg_fea[:,:,:,i:]的size和targetimg_fea[:,:,:,:-i]的size是一样的，都是[B, C, H/4, W/4-i]

            也就是说，代价体中第i个视差层的左目特征图和右目特征图是对应的，都是从第i个像素开始的部分，即x_l = x_r + i(d).也就是视差的特征对应上了！！

            然后左右视差层特征在通道维度拼接，构成视差空间

            """

  

             cost[:, :C, i, :,i:]   = refimg_fea[:,:,:,i:]

             cost[:, C:, i, :,i:] = targetimg_fea[:,:,:,:-i]# [:-i]表示从0到倒数第i个元素，不包括倒数第i个元素

            else:

             cost[:, :refimg_fea.size()[1], i, :,:]   = refimg_fea

             cost[:, refimg_fea.size()[1]:, i, :,:]   = targetimg_fea

        cost = cost.contiguous()

        # dres0对应3D卷积网络的3Dconv0

        cost0 = self.dres0(cost)

        # dres1对应3D卷积网络的3Dconv1

        cost0 = self.dres1(cost0) + cost0

        # dres2对应3D卷积网络的hourglass1，

        # dres3对应3D卷积网络的hourglass2，

        # dres4对应3D卷积网络的hourglass3

        out1, pre1, post1 = self.dres2(cost0, None, None)

        # 叠加前面的结果，3 output [output_1, outpu_t2, output_3]

        out1 = out1+cost0

  

        out2, pre2, post2 = self.dres3(out1, pre1, post1)

        out2 = out2+cost0

  

        out3, pre3, post3 = self.dres4(out2, pre1, post2)

        out3 = out3+cost0

        # 在对out1, out2, out3进行分类（卷积），得到cost1, cost2, cost3

        # cost1, cost2, cost3：[B, 1, D/4, H/4, W/4]

        cost1 = self.classif1(out1)

        cost2 = self.classif2(out2) + cost1

        cost3 = self.classif3(out3) + cost2

  

        # 对cost1, cost2, cost3进行上采样，得到最终的视差图

        # 训练阶段，返回三个视差图，测试阶段只返回最后一个视差图

        if self.training:

            # 三线性插值，cost1，cost2上采样到[B, 1, maxdisp, H, W]，对应原图分辨率

            cost1 = F.upsample(cost1, [self.maxdisp,left.size()[2],left.size()[3]], mode='trilinear')

            cost2 = F.upsample(cost2, [self.maxdisp,left.size()[2],left.size()[3]], mode='trilinear')

            # 视差回归

            cost1 = torch.squeeze(cost1,1)

            # dim=1 指沿着视差候选维做 softmax。对于每个像素，得到一组和为 1 的概率

            pred1 = F.softmax(cost1,dim=1)

            # 对于每个像素，得到一组和为1的概率。disparityregression再用概率对候选视差0,1,..., maxdisp-1 求加权平均

            # pred1:[B, 1, H, W]

            pred1 = disparityregression(self.maxdisp)(pred1)

  

            cost2 = torch.squeeze(cost2,1)

            pred2 = F.softmax(cost2,dim=1)

            pred2 = disparityregression(self.maxdisp)(pred2)

  

        cost3 = F.upsample(cost3, [self.maxdisp,left.size()[2],left.size()[3]], mode='trilinear')

        cost3 = torch.squeeze(cost3,1)

        pred3 = F.softmax(cost3,dim=1)

        #For your information: This formulation 'softmax(c)' learned "similarity"

        #while 'softmax(-c)' learned 'matching cost' as mentioned in the paper.

        #However, 'c' or '-c' do not affect the performance because feature-based cost volume provided flexibility.

        pred3 = disparityregression(self.maxdisp)(pred3)

        # 训练阶段会有3个loss,main.py中对三者分别计算Smooth L1 loss，再加权求和

        if self.training:

            return pred1, pred2, pred3

        else:

            return pred3
```

再来额外解释一下沙漏模型，这是非常重要的创新点：
```python
class hourglass(nn.Module):

    def __init__(self, inplanes):

        super(hourglass, self).__init__()

        # 论文表1 每个hourglass模块由四部分组成：
        """
        conv1 + conv2  →  3Dstack1_1
        conv3 + conv4  →  3Dstack1_2
        conv5 + skip   →  3Dstack1_3
        conv6 + cost0  →  3Dstack1_4
        1. conv1: 3D卷积 + BN + ReLU，步长为2，通道数翻倍

        2. conv2: 3D卷积 + BN + ReLU，步长为1，通道数不变

        3. conv3: 3D卷积 + BN + ReLU，步长为2，通道数不变

        4. conv4: 3D卷积 + BN + ReLU，步长为1，通道数不变

        5. conv5: 3D转置卷积 + BN，步长为2，通道数不变

        6. conv6: 3D转置卷积 + BN，步长为2，通道数减半

        """

        self.conv1 = nn.Sequential(convbn_3d(inplanes, inplanes*2, kernel_size=3, stride=2, pad=1),

                                   nn.ReLU(inplace=True))

  

        self.conv2 = convbn_3d(inplanes*2, inplanes*2, kernel_size=3, stride=1, pad=1)

  

        self.conv3 = nn.Sequential(convbn_3d(inplanes*2, inplanes*2, kernel_size=3, stride=2, pad=1),

                                   nn.ReLU(inplace=True))

  

        self.conv4 = nn.Sequential(convbn_3d(inplanes*2, inplanes*2, kernel_size=3, stride=1, pad=1),

                                   nn.ReLU(inplace=True))

  

        self.conv5 = nn.Sequential(nn.ConvTranspose3d(inplanes*2, inplanes*2, kernel_size=3, padding=1, output_padding=1, stride=2,bias=False),

                                   nn.BatchNorm3d(inplanes*2)) #+conv2

  

        self.conv6 = nn.Sequential(nn.ConvTranspose3d(inplanes*2, inplanes, kernel_size=3, padding=1, output_padding=1, stride=2,bias=False),

                                   nn.BatchNorm3d(inplanes)) #+x

  

    def forward(self, x ,presqu, postsqu):

        out  = self.conv1(x) #in:1/4 out:1/8

        pre  = self.conv2(out) #in:1/8 out:1/8

        if postsqu is not None:

           pre = F.relu(pre + postsqu, inplace=True)

        else:

           pre = F.relu(pre, inplace=True)

  

        out  = self.conv3(pre) #in:1/8 out:1/16

        out  = self.conv4(out) #in:1/16 out:1/16

  

        if presqu is not None:

           post = F.relu(self.conv5(out)+presqu, inplace=True) #in:1/16 out:1/8

        else:

           post = F.relu(self.conv5(out)+pre, inplace=True)

  

        out  = self.conv6(post)  #in:1/8 out:1/4

  

        return out, pre, post
```
# 附录

关于代价空间构建的解释：

```
 cost[:, :C, i, :,i:]   = refimg_fea[:,:,:,i:]
 cost[:, C:, i, :,i:] = targetimg_fea[:,:,:,:-i]
```

额外解释：

先把 `cost` 看成一叠“视差平面”。循环每次固定一个 `i`，往第 `i` 个平面里放左右特征。

```
cost[:, :C, i, :, i:] = refimg_fea[:, :, :, i:]
cost[:, C:,  i, :, i:] = targetimg_fea[:, :, :, :-i]
```

这段里 `C` 是特征通道数。`cost` 的维度是 `[B, 2C, D/4, H/4, W/4]`，所以 `cost[:, ..., i, :, ...]` 中的 `i` 是**视差轴**上的索引。

*   `cost[:, :C, ...]`：代价体前 `C` 个通道，放左图特征。
*   `cost[:, C:, ...]`：代价体后 `C` 个通道，放右图特征。
*   `i:`：代价体宽度从第 `i` 列开始放。
*   右侧的 `:-i`：右特征图去掉末尾 `i` 列。

用一个简单例子：假设特征图宽度 `W=6`，当前 `i=2`。左、右特征的列号分别是：

```
左特征：  0  1  2  3  4  5
右特征：  0  1  2  3  4  5
```

`cost` 的第 `i=2` 个视差平面，在宽度方向上得到：

```
cost 的 x：     0    1   2          3          4          5
左图特征：      0    0   左[2]      左[3]      左[4]      左[5]
右图特征：      0    0   右[0]      右[1]      右[2]      右[3]
```

前两列没有填，保持初始化时的零。关键是从 `x=2` 开始，左右特征按位置配对：

```
cost x=2：左[2] 和右[0]
cost x=3：左[3] 和右[1]
cost x=4：左[4] 和右[2]
cost x=5：左[5] 和右[3]
```

也就是代价体位置 `x` 上放入：

```
左图特征 x     和     右图特征 x-i
```

这正是视差 `i` 的含义：左图位置比右图对应位置向右偏 `i` 列。

**代码里左右两边的宽度也正好相等**：左边 `i:` 有 `W-i` 列，右边 `:-i` 也有 `W-i` 列，因此能一一放入代价体同一片区域。

`i=0` 时，`:-i` 会变成 `:0`，右特征切片为空，所以代码用 `else` 分支单独把完整左右特征放进去。
