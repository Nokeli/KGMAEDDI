import math
from typing import Hashable
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import lr_scheduler
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from utils import get_adj_mat, load_feat, normalize_adj, preprocess_adj, get_train_test_set
import sys
import time
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from time import gmtime, strftime, localtime
import numpy as np
#import torchsnooper
from torch_geometric.nn import GCNConv, GATConv
from utils import get_adj_mat

'''Model definition'''
import sys
import torch
import random
import numpy as np
import copy
from aggregator import Aggregator


# 构建知识图谱的KGCN网络
class KGCN(torch.nn.Module):
    """
    input：药物的list列表，其中输入的药物list的标号为图谱中实体的编号
    output：药物节点的embedding
    构建参数：
    num_drug_entity: 药物实体的个数
    num_ent : 图谱中实体的个数
    num_rel: 图谱中关系的个数
    kg：构建好的图谱
    args: 参数
    device: CPU or GPU
    """

    def __init__(self, num_drug_entity, num_ent, num_rel, kg, args, device):
        super(KGCN, self).__init__()
        self.num_drug_entity = num_drug_entity
        self.num_ent = num_ent
        self.num_rel = num_rel
        self.n_iter = args.n_iter
        # self.batch_size = args.batch_size
        self.dim = args.dim
        self.n_neighbor = args.neighbor_sample_size
        self.kg = kg
        self.device = device
        self.aggregator = Aggregator(self.num_drug_entity, self.dim, args.aggregator)

        self._gen_adj()

        self.drug = torch.nn.Embedding(num_drug_entity, args.dim)
        self.ent = torch.nn.Embedding(num_ent, args.dim)
        self.rel = torch.nn.Embedding(num_rel, args.dim)
    def _gen_adj(self):
        '''
        Generate adjacency matrix for entities and relations
        Only cares about fixed number of samples
        '''
        self.adj_ent = torch.empty(self.num_ent, self.n_neighbor, dtype=torch.long)
        self.adj_rel = torch.empty(self.num_ent, self.n_neighbor, dtype=torch.long)

        for e in self.kg:
            if len(self.kg[e]) >= self.n_neighbor:
                neighbors = random.sample(self.kg[e], self.n_neighbor)
            else:
                neighbors = random.choices(self.kg[e], k=self.n_neighbor)

            self.adj_ent[e] = torch.LongTensor([ent for _, ent in neighbors])
            self.adj_rel[e] = torch.LongTensor([rel for rel, _ in neighbors])
        self.adj_ent = self.adj_ent.to(self.device)
        self.adj_rel = self.adj_rel.to(self.device)

    def forward(self, drug_entity_list):
        '''
        input: drug_entity_list is a list of drug 编号为图谱的实体的参数
        drug_entity_list : [number of drug]
        '''
        self.list_size = drug_entity_list.size(0)
        # change to [batch_size, 1]
        u = drug_entity_list.view((-1, 1))
        #        u = u.to(self.device)

        # [number of drug, dim]
        #       user_embeddings = self.drug(u)
        user_embeddings = self.drug(u).squeeze(dim=1)

        entities, relations = self._get_neighbors(u)

        item_embeddings = self._aggregate(user_embeddings, entities, relations)

        return item_embeddings

    # @torchsnooper.snoop()
    def _get_neighbors(self, v):
        '''
        v is batch sized indices for items
        v: [batch_size, 1]
        '''
        entities = [v]
        relations = []

        for h in range(self.n_iter):
            test = self.adj_ent[entities[h]]
            test = test.view((self.list_size, -1))
            neighbor_entities = (self.adj_ent[entities[h]]).view((self.list_size, -1))
            neighbor_relations = (self.adj_rel[entities[h]]).view((self.list_size, -1))
            entities.append(neighbor_entities)
            relations.append(neighbor_relations)

        return entities, relations

    def _aggregate(self, user_embeddings, entities, relations):
        '''
        Make item embeddings by aggregating neighbor vectors
        '''
        entity_vectors = [self.ent(entity) for entity in entities]
        relation_vectors = [self.rel(relation) for relation in relations]

        for i in range(self.n_iter):
            if i == self.n_iter - 1:
                act = torch.tanh
            else:
                act = torch.sigmoid

            entity_vectors_next_iter = []
            for hop in range(self.n_iter - i):
                vector = self.aggregator(
                    self_vectors=entity_vectors[hop],
                    neighbor_vectors=entity_vectors[hop + 1].view((self.list_size, -1, self.n_neighbor, self.dim)),
                    neighbor_relations=relation_vectors[hop].view((self.list_size, -1, self.n_neighbor, self.dim)),
                    user_embeddings=entity_vectors[hop],
                    act=act)
                entity_vectors_next_iter.append(vector)
            entity_vectors = entity_vectors_next_iter
            # for hop in range(self.n_iter - i):
            #     vector = self.aggregator(
            #         self_vectors=entity_vectors[hop],
            #         neighbor_vectors=entity_vectors[hop + 1],
            #         neighbor_relations=relation_vectors[hop],
            #         user_embeddings=entity_vectors[hop],
            #         act=act)
            #     entity_vectors_next_iter.append(vector)
            # entity_vectors = entity_vectors_next_iter

        return entity_vectors[0].view((self.list_size, self.dim))


# Graph Attention network
class GAT(torch.nn.Module):
    def __init__(self, num_nodes, num_outputs, num_hidden, init_feat=64):
        super(GAT, self).__init__()
        self.X = nn.Parameter(torch.randn((num_nodes, init_feat)), requires_grad=True)
        nn.init.xavier_uniform_(self.X)  # Initialize node feature matrix with xavier initialization
        # Define two conv layers
        self.conv1 = GATConv(init_feat, num_hidden, dropout=0.5, heads=2, concat=False)
        self.conv2 = GATConv(num_hidden, num_outputs, dropout=0.5, heads=2, concat=False)

    def forward(self, edge_index):
        x = self.conv1(self.X, edge_index)

        x = self.conv2(x, edge_index)

        return x


# Generator definition with WGAN style
#生成器添加了一个relu层
class Generator(nn.Module):
    def __init__(self, num_inputs, num_outputs):
        super(Generator, self).__init__()
        self.l1 = nn.Linear(num_inputs, 100)
        self.l2 = nn.Linear(100, num_outputs)
        self.relu = F.relu
        self.dropout = nn.Dropout()

    def forward(self, x):
        x = self.l1(x)
        x = self.relu(x)
        x = self.l2(x)

        return x


class MLP(nn.Module):
    def __init__(self, num_inputs, num_outputs):
        super(MLP, self).__init__()
        self.l1 = nn.Linear(num_inputs, 100)
        self.l2 = nn.Linear(100, num_outputs)
        self.relu = F.relu
        self.dropout = nn.Dropout()

    def forward(self, x):
        x = self.l1(x)

        x = self.l2(x)

        return x


# WGAN Style discriminator
class Discriminator(nn.Module):
    def __init__(self, num_inputs, num_outputs):
        super(Discriminator, self).__init__()
        self.l1 = nn.Linear(num_inputs, 100)
        self.l2 = nn.Linear(100, num_outputs)
        self.relu = F.relu

    def forward(self, x):
        x = self.l1(x)
        x = self.relu(x)
        x = self.l2(x)

        y = x.mean(0)
        return y


class DNN(nn.Module):
    def __init__(self, num_inputs, num_outputs):
        super(DNN, self).__init__()

        # self.layers = nn.Sequential(nn.Linear(num_inputs, 512), nn.ReLU(), nn.BatchNorm1d(512), nn.Dropout(0.3),
        #                             nn.Linear(512, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.3),
        #                             nn.Linear(256, num_outputs)
        #                             )
        self.layers = nn.Sequential(nn.Linear(num_inputs, 256),nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.3),
                                    nn.Linear(256, num_outputs)
                                    )

    def forward(self, x):
        output = torch.sigmoid(self.layers(x))
        return output

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder_one = nn.Sequential(nn.Linear(80, 64),
                                     nn.ReLU(),
                                     nn.Linear(64,64)
                                     )
        self.encoder_two = nn.Sequential(nn.Linear(256,128),
                                         nn.ReLU(),
                                         nn.Linear(128,128))
        self.fc = nn.Linear(192,60)

        self.decoder_one = nn.Sequential(nn.Linear(60,64),
                                         nn.ReLU(),
                                         nn.Linear(64,80))
        self.decoder_two = nn.Sequential(nn.Linear(60,128),
                                         nn.ReLU(),
                                         nn.Linear(128,256))
        self.relu = nn.ReLU()
    def forward(self,gcn_output,attrix):
        encoder_one = self.encoder_one(gcn_output)
        encoder_two = self.encoder_two(attrix)
        x = torch.concatenate((encoder_one,encoder_two),dim=1)
        x = self.fc(x)
        x1 = self.relu(x)
        decoder_one = self.decoder_one(x1)
        decoder_two = self.decoder_two(x1)
        return x, decoder_one,decoder_two


# class CrossAttention(nn.Module):
#     def __init__(self, embed_dim):
#         super(CrossAttention, self).__init__()
#         self.attn = nn.MultiheadAttention(embed_dim, num_heads=8)
#
#     def forward(self, x1, x2):
#         """
#         x1 和 x2 是两种模态的嵌入表示
#         使用交叉注意力进行融合
#         """
#         return self.attn(x1, x2, x2)[0]  # 只返回融合后的输出
#
#
# # 定义Fus-MAE模型
# class FusMAEModel(nn.Module):
#     def __init__(self, embed_dim=80, num_layers=2, mask_ratio=0.75):
#         super(FusMAEModel, self).__init__()
#         self.embed_dim = embed_dim
#         self.num_layers = num_layers
#         self.mask_ratio = mask_ratio
#
#         # Encoder层
#         self.encoder = FusMAEEncoder(embed_dim, num_layers)
#
#         # Decoder层
#         self.decoder_x1 = FusMAEDecoder(embed_dim)  # 用于重建模态1（如分子描述符）
#         self.decoder_x2 = FusMAEDecoder(embed_dim)  # 用于重建模态2（如药物图像）
#
#         # 重建损失函数（MSE Loss）
#         self.reconstruction_loss = nn.MSELoss()
#
#     def forward(self, x1, x2):
#         """
#         模型的前向传播。
#
#         :param x1: 第一模态的药物表征数据（如分子描述符）
#         :param x2: 第二模态的药物表征数据（如药物图像）
#         :param target_x1: 真实的第一模态药物表征（用于计算重建损失）
#         :param target_x2: 真实的第二模态药物表征（用于计算重建损失）
#         :return: 重建后的药物表征和损失
#         """
#         # 对输入数据进行掩码处理
#         x1_masked, mask1 = self.mask_data(x1)
#         x2_masked, mask2 = self.mask_data(x2)
#
#         # 前向传播过程
#         encoded = self.encoder(x1_masked, x2_masked)
#
#         # 使用不同的解码器进行重建
#         decoded_x1 = self.decoder_x1(encoded)
#         decoded_x2 = self.decoder_x2(encoded)
#
#         # 计算重建损失
#         loss_x1 = self.compute_loss(decoded_x1, x1)
#         loss_x2 = self.compute_loss(decoded_x2, x2)
#
#         # 总损失是两个模态损失的加权和
#         total_loss = loss_x1 + loss_x2
#         return encoded, total_loss
#
#     def mask_data(self, x, mask_ratio=0.3):
#         if mask_ratio is None:
#             mask_ratio = self.mask_ratio  # 默认掩码比例为0.75
#         # 克隆输入数据，确保不修改原始数据
#         x_copy = x.clone()
#         mask = torch.rand(x_copy.shape[0], device=x.device) < mask_ratio  # 生成掩码
#         x_copy[mask] = 0  # 将掩码部分置为0（不修改原始数据）
#         return x_copy, mask
#
#     def compute_loss(self, decoded, target):
#         """
#         计算重建损失
#
#         :param decoded: 模型输出的重建结果
#         :param target: 真实的药物表征
#         :return: 损失值
#         """
#         return self.reconstruction_loss(decoded, target)
#
#
# # 定义Fus-MAE的编码器
# class FusMAEEncoder(nn.Module):
#     def __init__(self, embed_dim, num_layers):
#         super(FusMAEEncoder, self).__init__()
#         self.cross_attention = CrossAttention(embed_dim)
#         self.encoder_blocks = nn.ModuleList(
#             [nn.TransformerEncoderLayer(d_model=embed_dim, nhead=8) for _ in range(num_layers)])
#
#     def forward(self, x1, x2):
#         """
#         编码器的前向传播过程
#
#         :param x1: 第一模态的输入（如分子描述符）
#         :param x2: 第二模态的输入（如药物图像）
#         :return: 融合后的编码特征
#         """
#         # 初步融合
#         fused = self.cross_attention(x1, x2)  # 融合两个模态的特征
#         for layer in self.encoder_blocks:
#             fused = layer(fused)
#         return fused
#
#
# # 定义Fus-MAE的解码器
# class FusMAEDecoder(nn.Module):
#     def __init__(self, embed_dim):
#         super(FusMAEDecoder, self).__init__()
#         self.decoder = nn.Linear(embed_dim, 80)  # 假设最终的输出大小为128维
#
#     def forward(self, x):
#         """
#         解码器的前向传播
#
#         :param x: 编码后的输入
#         :return: 重建后的药物表征
#         """
#         return self.decoder(x)
class XAttnEncoder(nn.Module):
    """跨模态编码器（含双向交叉注意力）"""

    def __init__(self, dim=120, num_heads=4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        # 模态特定投影
        self.proj_A = nn.Linear(dim, dim)
        self.proj_B = nn.Linear(dim, dim)

        # 交叉注意力参数
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, 2 * dim)
        self.out_proj = nn.Linear(dim, dim)

        # MLP（Eq.3）
        self.mlp = nn.Sequential(
            nn.Linear(2 * dim, 2* dim),
            nn.GELU(),
            nn.Linear(2*dim, 2*dim)
        )

    def cross_attention(self, x, y):
        """双向交叉注意力计算"""
        q = self.q_proj(x).view(-1, self.num_heads, self.dim // self.num_heads)
        k, v = self.kv_proj(y).chunk(2, dim=-1)
        k = k.view(-1, self.num_heads, self.dim // self.num_heads)
        v = v.view(-1, self.num_heads, self.dim // self.num_heads)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(-1, self.dim)
        return self.out_proj(out)

    def forward(self, A, B):
        """输入：A和B的形状均为[B, 256]"""
        # 模态特定投影
        z_A = self.proj_A(A)
        z_B = self.proj_B(B)

        # 双向交叉注意力融合
        ca_AB = self.cross_attention(z_A, z_B)  # 用B的信息增强A
        ca_BA = self.cross_attention(z_B, z_A)  # 用A的信息增强B
        fused = torch.cat([z_A + ca_BA, z_B + ca_AB], dim=-1)  # 双向增强

        # MLP处理
        out = self.mlp(fused)+fused
        return out


class XAttnDecoder(nn.Module):
    """跨模态解码器"""

    def __init__(self, dim=120, num_heads=4):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )

    def forward(self, x, context):
        """用context模态预测当前模态"""
        x_cross, _ = self.cross_attn(
            query=x.unsqueeze(1),
            key=context.unsqueeze(1),
            value=context.unsqueeze(1)
        )
        x_cross = x_cross.squeeze(1)
        out = x + x_cross + self.mlp(x + x_cross)
        return out


class FusMAE(nn.Module):
    """支持双向跨模态预测的完整模型"""

    def __init__(self, dim=120, mask_ratio=0.75, num_layers=2):
        super().__init__()
        self.dim = dim
        self.mask_ratio = mask_ratio
        self.mask_token = nn.Parameter(torch.randn(dim))
        self.cls_token = nn.Parameter(torch.randn(dim))

        # 编码器
        self.xattn_encoder = XAttnEncoder(dim)
        self.encoder_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(dim*2, nhead=4, batch_first=True)
            for _ in range(num_layers - 1)
        ])

        # 双向解码器
        self.decoder_A = XAttnDecoder(dim)  # 用B预测A
        self.decoder_B = XAttnDecoder(dim)  # 用A预测B
        self.proj_A = nn.Linear(dim, dim)  # 模态A重建头
        self.proj_B = nn.Linear(dim, dim)  # 模态B重建头

    def _random_masking(self, x):
        """对输入向量的部分维度进行掩码"""
        B, D = x.shape
        mask = torch.rand(B, D, device=x.device) > self.mask_ratio
        masked_x = torch.where(mask, x, self.mask_token)
        return masked_x, mask

    def forward(self, A, B):
        # 1. 维度级掩码
        masked_A, mask_A = self._random_masking(A)  # [B,256], [B,256]
        masked_B, mask_B = self._random_masking(B)

        # 2. 跨模态编码
        z0 = self.xattn_encoder(masked_A, masked_B)  # [B, 2*dim]
        #z0 = torch.cat([z0, self.cls_token.expand(A.size(0), -1)], dim=1)

        # 3. Transformer编码
        z = z0
        for layer in self.encoder_layers:
            z = layer(z)
        z_A, z_B = z[:, :self.dim], z[:, self.dim:]  # 分离模态特征

        # 4. 双向跨模态解码
        rec_A = self.proj_A(self.decoder_A(z_A, z_B))  # 用B预测A
        rec_B = self.proj_B(self.decoder_B(z_B, z_A))  # 用A预测B

        return {
            'rec_A': rec_A,
            'rec_B': rec_B,
            'mask_A': mask_A,
            'mask_B': mask_B,
            'latent': z[:, :self.dim]
        }

    def compute_loss(self, outputs, A, B):
        """双向重建损失计算"""
        # 计算A中被掩码部分的损失（用B预测A）
        loss_A = F.mse_loss(outputs['rec_A'][~outputs['mask_A']], A[~outputs['mask_A']])
        # 计算B中被掩码部分的损失（用A预测B）
        loss_B = F.mse_loss(outputs['rec_B'][~outputs['mask_B']], B[~outputs['mask_B']])
        return (loss_A + loss_B) / 2  # 平均损失
class Model(nn.Module):
    def __init__(self, num_drug_entity, num_ent, num_rel, kg, args, device, gcn_outputs, num_outputs, attr_dim):
        super(Model, self).__init__()
        # self.GCN = GCN(num_nodes,gcn_outputs,gcn_hidden)
        # self.encoder = GAT(num_nodes,gcn_outputs,gcn_hidden) #Topology structure encoder with GAT
        self.encoder = KGCN(num_drug_entity, num_ent, num_rel, kg, args, device)
        # self.g_t = MLP(gcn_outputs, num_outputs)  # Projecting structural embedding to the common space
        # self.g_t2a = Generator(num_outputs, attr_dim)  # Generator for structure to attribute
        # self.g_a = MLP(attr_dim, num_outputs)  # MLP to encoding drug attribute
        # self.g_a2t = Generator(num_outputs, gcn_outputs)
        # Generator for attribute to structure
        #self.autoencoder = Autoencoder()
        #self.classifier = DNN(num_outputs * 4, 1)
        self.fusmae = FusMAE(dim=80, mask_ratio=0.1)
        #self.classifier = DNN(396*2, 1)
        self.classifier = DNN(240 * 2, 1)
        self.sigmod = nn.Sigmoid()

    def forward(self, drug_entity_list, attr_mtx, x, *args):
        # 通过图卷积得到节点特征，维度为(1710,80)
        gcn_out = self.encoder(drug_entity_list)
        # 通过MLP网络将图卷积的特征进行处理得道：（1710,128）
        # 将预训练好的药物特征进行MLP映射，得到（1710,128）
        #output, feak_topo_embedding, feak_attr_embedding = self.autoencoder(gcn_out,attr_mtx)
        # 通过生成器将药物特征映射到图特征空间，得到（1710,80）
        output = self.fusmae(gcn_out,attr_mtx)
        # Concatnation
        embedding = torch.hstack([gcn_out,output['latent'],attr_mtx])
        # attr_mtx = 256 gcn_out=80 attr_emd = 128 topo_embed = 128

        x = x.long()

        X = torch.hstack([embedding[x[:, 0]], embedding[x[:, 1]]])
        result = self.classifier(X)
        # return output, gcn_out, attr_mtx, feak_topo_embedding,feak_attr_embedding
        return result,gcn_out,attr_mtx,output['rec_A'],output['rec_B']


def get_edge_index(edge_list):
    edge_list_image = edge_list[:, [1, 0]]
    edge_list_image
    edge_index = np.vstack([edge_list, edge_list_image])
    edge_index = torch.tensor(edge_index, dtype=torch.long)

    return edge_index.t().contiguous()
