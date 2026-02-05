import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from model.pytorch.cell import DCGRUCell
import numpy as np
from model.pytorch.similarity import batch_cosine_similarity, batch_dot_similarity

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MatrixMultiplier(nn.Module):
    def __init__(self):
        super(MatrixMultiplier, self).__init__()
        self.w1 = nn.Parameter(torch.randn(1))
        self.w2 = nn.Parameter(torch.randn(1))
        self.w3 = nn.Parameter(torch.randn(1))

    def forward(self, A, B, C):
        # 使用 softmax 将权重转换为概率形式，使得它们之和为1
        weights = F.softmax(torch.cat((self.w1, self.w2, self.w3), dim=0), dim=0)

        # 相应矩阵与权重相乘
        output = A * weights[0] + B * weights[1] + C * weights[2]
        return output

class WeightedMatrixFusion(nn.Module):
    def __init__(self, seq_len):
        super(WeightedMatrixFusion, self).__init__()
        self.seq_len = seq_len
        self.weights = nn.Parameter(torch.randn(seq_len))

    def forward(self, input_list):
        # 使用 softmax 将权重转换为概率形式，使得它们之和为1
        weights = F.softmax(self.weights, dim=0)

        # 将列表中的元素堆叠为一个大的矩阵，形状为 (seq_len, batch_size, hidden_size)
        input_matrix = torch.cat(input_list, dim=0)

        # 相应矩阵与权重相乘
        output = torch.sum(input_matrix * weights[:, None, None], dim=0)
        return output.unsqueeze(0)


class graph_constructor(nn.Module):
    def __init__(self, nnodes, k, dim, alpha=3):
        super(graph_constructor, self).__init__()

        self.emb1 = nn.Embedding(nnodes, dim)
        self.emb2 = nn.Embedding(nnodes, dim)
        self.lin1 = nn.Linear(dim, dim)
        self.lin2 = nn.Linear(dim, dim)
        self.nnodes = nnodes
        self.k = k
        self.dim = dim
        self.alpha = alpha

    def forward(self, idx):
        nodevec1 = self.emb1(idx)
        nodevec2 = self.emb2(idx)

        nodevec1 = torch.tanh(self.alpha * self.lin1(nodevec1))
        nodevec2 = torch.tanh(self.alpha * self.lin2(nodevec2))

        a = torch.mm(nodevec1, nodevec2.transpose(1, 0)) - torch.mm(nodevec2, nodevec1.transpose(1, 0))
        adj = F.relu(torch.tanh(self.alpha * a))
        mask = torch.zeros(idx.size(0), idx.size(0)).to(device)
        mask.fill_(float('0'))
        s1, t1 = (adj + torch.rand_like(adj) * 0.01).topk(self.k, 1)
        mask.scatter_(1, t1, s1.fill_(1))
        adj = adj * mask
        return adj

    def fullA(self, idx):
        if self.static_feat is None:
            nodevec1 = self.emb1(idx)
            nodevec2 = self.emb2(idx)
        else:
            nodevec1 = self.static_feat[idx, :]
            nodevec2 = nodevec1

        nodevec1 = torch.tanh(self.alpha * self.lin1(nodevec1))
        nodevec2 = torch.tanh(self.alpha * self.lin2(nodevec2))

        a = torch.mm(nodevec1, nodevec2.transpose(1, 0)) - torch.mm(nodevec2, nodevec1.transpose(1, 0))
        adj = F.relu(torch.tanh(self.alpha * a))
        return adj


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def cosine_similarity_torch(x1, x2=None, eps=1e-8):
    x2 = x1 if x2 is None else x2
    w1 = x1.norm(p=2, dim=1, keepdim=True)
    w2 = w1 if x2 is x1 else x2.norm(p=2, dim=1, keepdim=True)
    return torch.mm(x1, x2.t()) / (w1 * w2.t()).clamp(min=eps)


def sample_gumbel(shape, eps=1e-20):
    U = torch.rand(shape).to(device)
    return -torch.autograd.Variable(torch.log(-torch.log(U + eps) + eps))


def gumbel_softmax_sample(logits, temperature, eps=1e-10):
    sample = sample_gumbel(logits.size(), eps=eps)
    y = logits + sample
    return F.softmax(y / temperature, dim=-1)


class Seq2SeqAttrs:
    def __init__(self, **model_kwargs):
        # self.adj_mx = adj_mx
        self.max_diffusion_step = int(model_kwargs.get('max_diffusion_step', 2))
        self.cl_decay_steps = int(model_kwargs.get('cl_decay_steps', 1000))
        self.filter_type = model_kwargs.get('filter_type', 'laplacian')
        self.num_nodes = int(model_kwargs.get('num_nodes', 1))
        self.num_rnn_layers = int(model_kwargs.get('num_rnn_layers', 1))
        self.rnn_units = int(model_kwargs.get('rnn_units'))
        self.hidden_state_size = self.num_nodes * self.rnn_units


class EncoderModel(nn.Module, Seq2SeqAttrs):
    def __init__(self, **model_kwargs):
        nn.Module.__init__(self)
        Seq2SeqAttrs.__init__(self, **model_kwargs)
        self.input_dim = int(model_kwargs.get('input_dim', 1))
        self.seq_len = int(model_kwargs.get('seq_len'))  # for the encoder
        self.dcgru_layers = nn.ModuleList(
            [DCGRUCell(self.rnn_units, self.max_diffusion_step, self.num_nodes,
                       filter_type=self.filter_type) for _ in range(self.num_rnn_layers)])

    def forward(self, inputs, adj, hidden_state=None):
        """
        Encoder forward pass.
        :param inputs: shape (batch_size, self.num_nodes * self.input_dim)
        :param hidden_state: (num_layers, batch_size, self.hidden_state_size)
               optional, zeros if not provided
        :return: output: # shape (batch_size, self.hidden_state_size)
                 hidden_state # shape (num_layers, batch_size, self.hidden_state_size)
                 (lower indices mean lower layers)
        """
        batch_size, _ = inputs.size()  # 64,27
        if hidden_state is None:
            hidden_state = torch.zeros((self.num_rnn_layers, batch_size, self.hidden_state_size),
                                       device=device)  # 1,64,1728
        hidden_states = []
        output = inputs
        for layer_num, dcgru_layer in enumerate(self.dcgru_layers):
            next_hidden_state = dcgru_layer(output, hidden_state[layer_num], adj)
            hidden_states.append(next_hidden_state)
            output = next_hidden_state

        return output, torch.stack(hidden_states)  # runs in O(num_layers) so not too slow
        # output64,1728,torch.stack(hidden_states)1,64,1728，内容是一样的


class DecoderModel(nn.Module, Seq2SeqAttrs):
    def __init__(self, **model_kwargs):
        # super().__init__(is_training, adj_mx, **model_kwargs)
        nn.Module.__init__(self)
        Seq2SeqAttrs.__init__(self, **model_kwargs)
        self.output_dim = int(model_kwargs.get('output_dim', 1))
        self.horizon = int(model_kwargs.get('horizon', 1))  # for the decoder
        self.projection_layer = nn.Linear(self.rnn_units, self.output_dim)
        self.dcgru_layers = nn.ModuleList(
            [DCGRUCell(self.rnn_units, self.max_diffusion_step, self.num_nodes,
                       filter_type=self.filter_type) for _ in range(self.num_rnn_layers)])

    def forward(self, inputs, adj, hidden_state=None):
        """
        :param inputs: shape (batch_size, self.num_nodes * self.output_dim)
        :param hidden_state: (num_layers, batch_size, self.hidden_state_size)
               optional, zeros if not provided
        :return: output: # shape (batch_size, self.num_nodes * self.output_dim)
                 hidden_state # shape (num_layers, batch_size, self.hidden_state_size)
                 (lower indices mean lower layers)
        """
        hidden_states = []
        output = inputs
        for layer_num, dcgru_layer in enumerate(self.dcgru_layers):
            next_hidden_state = dcgru_layer(output, hidden_state[layer_num], adj)
            hidden_states.append(next_hidden_state)
            output = next_hidden_state

        projected = self.projection_layer(output.view(-1, self.rnn_units))
        output = projected.view(-1, self.num_nodes * self.output_dim)

        return output, torch.stack(hidden_states)


class GTSModel(nn.Module, Seq2SeqAttrs):
    def __init__(self, temperature, logger, **model_kwargs):
        super().__init__()
        self._train_kwargs = model_kwargs.get('train')  # 训练的一些参数
        Seq2SeqAttrs.__init__(self, **model_kwargs)
        self.encoder_model = EncoderModel(**model_kwargs)
        self.decoder_model = DecoderModel(**model_kwargs)
        self.cl_decay_steps = int(model_kwargs.get('cl_decay_steps', 1000))
        self.use_curriculum_learning = bool(model_kwargs.get('use_curriculum_learning', False))
        self._logger = logger
        self.temperature = temperature
        self.dim_fc = int(model_kwargs.get('dim_fc', False))  # dim_fc: 383552
        self.embedding_dim = 100
        self.conv1 = torch.nn.Conv1d(1, 8, 10, stride=1)  # .to(device)
        self.conv2 = torch.nn.Conv1d(8, 16, 10, stride=1)  # .to(device)
        self.hidden_drop = torch.nn.Dropout(0.2)
        self.fc = torch.nn.Linear(self.dim_fc, self.embedding_dim)  # dim_fc: 7919712/143712
        self.bn1 = torch.nn.BatchNorm1d(8)
        self.bn2 = torch.nn.BatchNorm1d(16)
        self.bn3 = torch.nn.BatchNorm1d(self.embedding_dim)
        self.fc_out = nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        self.fc_cat = nn.Linear(self.embedding_dim, 2)
        self.k = model_kwargs.get('knn_k')
        self.dim = model_kwargs.get('knn_k')
        self.seq_len = model_kwargs.get('seq_len')
        self.lin_mask = nn.Linear(self.num_nodes * 2, self.num_nodes)
        self.embedding = nn.Embedding(self.num_nodes, 64)
        self.fusion = MatrixMultiplier()
        self.atten = WeightedMatrixFusion(self.seq_len)
        self.graph_constructor = graph_constructor(self.num_nodes, k=self.k, dim=64, alpha=3)

        def encode_onehot(labels):
            classes = set(labels)
            classes_dict = {c: np.identity(len(classes))[i, :] for i, c in
                            enumerate(classes)}
            labels_onehot = np.array(list(map(classes_dict.get, labels)),
                                     dtype=np.int32)
            return labels_onehot

        # Generate off-diagonal interaction graph
        off_diag = np.ones([self.num_nodes, self.num_nodes])
        rel_rec = np.array(encode_onehot(np.where(off_diag)[0]), dtype=np.float32)
        rel_send = np.array(encode_onehot(np.where(off_diag)[1]), dtype=np.float32)
        self.rel_rec = torch.FloatTensor(rel_rec).to(device)
        self.rel_send = torch.FloatTensor(rel_send).to(device)

    def _compute_sampling_threshold(self, batches_seen):
        return self.cl_decay_steps / (
                self.cl_decay_steps + np.exp(batches_seen / self.cl_decay_steps))

    def encoder(self, inputs, adj):
        """
        Encoder forward pass
        :param inputs: shape (seq_len, batch_size, num_sensor * input_dim)
        :return: encoder_hidden_state: (num_layers, batch_size, self.hidden_state_size)
        """
        encoder_hidden_states = []
        encoder_hidden_state = None
        for t in range(self.encoder_model.seq_len):
            _, encoder_hidden_state = self.encoder_model(inputs[t], adj, encoder_hidden_state)
            encoder_hidden_states.append(encoder_hidden_state)
        return  encoder_hidden_states

    def decoder(self, encoder_hidden_state, adj, labels=None, batches_seen=None):
        """
        Decoder forward pass
        :param encoder_hidden_state: (num_layers, batch_size, self.hidden_state_size)
        :param labels: (self.horizon, batch_size, self.num_nodes * self.output_dim) [optional, not exist for inference]
        :param batches_seen: global step [optional, not exist for inference]
        :return: output: (self.horizon, batch_size, self.num_nodes * self.output_dim)
        """
        batch_size = encoder_hidden_state.size(1)
        go_symbol = torch.zeros((batch_size, self.num_nodes * self.decoder_model.output_dim),
                                device=device)
        decoder_hidden_state = encoder_hidden_state
        decoder_input = go_symbol

        outputs = []

        for t in range(self.decoder_model.horizon):
            decoder_output, decoder_hidden_state = self.decoder_model(decoder_input, adj,
                                                                      decoder_hidden_state)
            decoder_input = decoder_output
            outputs.append(decoder_output)
            if self.training and self.use_curriculum_learning:
                c = np.random.uniform(0, 1)
                if c < self._compute_sampling_threshold(batches_seen):
                    decoder_input = labels[t]
        outputs = torch.stack(outputs)
        return outputs

    def compute_similarity(self, matrix1, matrix2):
        # 计算矩阵相似度的函数，这里使用余弦相似度
        cos_similarity = torch.nn.functional.cosine_similarity(matrix1.flatten(), matrix2.flatten(), dim=0)
        return cos_similarity

    def compute_new_matrix(self, matrices):
        # 将四个矩阵转换为PyTorch的张量

        # 计算相似度
        similarity1 = self.compute_similarity(matrices[0], matrices[3])
        similarity2 = self.compute_similarity(matrices[1], matrices[3])
        similarity3 = self.compute_similarity(matrices[2], matrices[3])

        # 使用softmax对相似度进行归一化
        similarities = torch.tensor([similarity1, similarity2, similarity3])
        probabilities = F.softmax(6 * similarities, dim=0)

        # 计算新的矩阵
        new_matrix = matrices[0] * probabilities[0] + matrices[1] * probabilities[1] + matrices[2] * probabilities[2]

        return new_matrix

    def compute_topk_jaccard_similarity(self, adjacency_matrix, topk):

        num_nodes = adjacency_matrix.shape[0]
        # 计算节点之间的交集和并集
        intersection = torch.matmul(adjacency_matrix, adjacency_matrix)
        union = adjacency_matrix.sum(dim=1, keepdim=True) + adjacency_matrix.sum(dim=0, keepdim=True) - intersection

        # 计算 Jaccard 相似度
        jaccard_sim = intersection.float() / union.float()

        # 将对角线元素设为 0，避免节点与自身的相似度影响结果
        jaccard_sim.fill_diagonal_(0)

        # 找出 topk 个相似度最大的节点对
        _, indices = jaccard_sim.view(-1).topk(topk)
        row_indices = torch.div(indices, num_nodes, rounding_mode='floor')
        col_indices = indices % num_nodes
        # 构建新的邻接矩阵

        topk_adjacency_matrix = torch.zeros(num_nodes, num_nodes, device=adjacency_matrix.device)
        topk_adjacency_matrix[row_indices, col_indices] = 1

        return topk_adjacency_matrix

    def compute_topk_sorensen_similarity(self, adjacency_matrix, topk):
        num_nodes = adjacency_matrix.shape[0]
        # 计算节点之间的交集和并集
        intersection = torch.matmul(adjacency_matrix, adjacency_matrix)
        union = adjacency_matrix.sum(dim=1, keepdim=True) + adjacency_matrix.sum(dim=0, keepdim=True)

        # 计算 Sorensen 相似度
        sorensen_sim = (2 * intersection.float()) / union.float()

        # 将对角线元素设为 0，避免节点与自身的相似度影响结果
        sorensen_sim.fill_diagonal_(0)

        # 找出 topk 个相似度最大的节点对
        _, indices = sorensen_sim.view(-1).topk(topk)
        row_indices = torch.div(indices, num_nodes, rounding_mode='floor')
        col_indices = indices % num_nodes
        # 构建新的邻接矩阵
        topk_adjacency_matrix = torch.zeros(num_nodes, num_nodes, device=adjacency_matrix.device)
        topk_adjacency_matrix[row_indices, col_indices] = 1

        return topk_adjacency_matrix

    def forward(self, label, inputs, node_feas, temp, gumbel_soft, labels=None, batches_seen=None, k=None):
        """
        :param inputs: shape (seq_len, batch_size, num_sensor * input_dim)
        :param labels: shape (horizon, batch_size, num_sensor * output)
        :param batches_seen: batches seen till now
        :return: output: (self.horizon, batch_size, self.num_nodes * self.output_dim)
        """

        '''特征提取器'''
        x1 = inputs.transpose(1, 0).clone()
        x1 = x1.view(self.num_nodes, 1, -1)
        # x1 = node_feas.transpose(1, 0).view(self.num_nodes, 1, -1)   #x1(207,1,23990)，node_feas(23990,207)
        x1 = self.conv1(x1)  # x1(207,8,23981)
        x1 = F.relu(x1)
        x1 = self.bn1(x1)  # 归一化
        # x1 = self.hidden_drop(x1)
        x1 = self.conv2(x1)  # x1([207, 16, 23972])
        x1 = F.relu(x1)
        x1 = self.bn2(x1)
        x1 = x1.view(self.num_nodes, -1)  # torch.Size([207, 383552])
        x1 = self.fc(x1)
        x1 = F.relu(x1)  # torch.Size([27, 100])
        x1 = self.bn3(x1)

        knn_metric = 'cosine'
        from sklearn.neighbors import kneighbors_graph
        g = kneighbors_graph(x1.cpu().detach().numpy(), k, metric=knn_metric)
        g = np.array(g.todense(), dtype=np.float32)  # 55,55
        adj_cosine = torch.Tensor(g).to(device)  # adj_mx是knn图的邻接矩阵
        adj_knn = self.compute_topk_sorensen_similarity(adj_cosine, self.k)

        all_embeddings = self.embedding(torch.arange(self.num_nodes).to(device))
        weights_arr = all_embeddings
        weights = weights_arr.view(self.num_nodes, -1)
        # 自适应学习图结构
        cos_ji_mat = torch.matmul(weights, weights.T)
        normed_mat = torch.matmul(weights.norm(dim=-1).view(-1, 1), weights.norm(dim=-1).view(1, -1))
        cos_ji_mat = cos_ji_mat / normed_mat

        topk_num = self.k
        topk_indices_ji = torch.topk(cos_ji_mat, topk_num, dim=-1)[1]

        node_num = topk_indices_ji.size(0)
        # 创建一个全零的邻接矩阵
        adj_cos = torch.zeros((node_num, node_num)).to(device)
        # 根据 topk_indices_ji，设置邻接矩阵中对应位置为 1
        for i in range(node_num):
            adj_cos[i, topk_indices_ji[i]] = 1

        logits = .8 * torch.ones(self.num_nodes ** 2, 2).to(device)
        y = logits
        logits[:, 1] = 0
        adj_parameter = torch.nn.functional.gumbel_softmax(logits, hard=True)
        adj_parameter = adj_parameter[:, 0].clone().reshape(self.num_nodes, -1)

        adj_FC = self.graph_constructor(torch.arange(self.num_nodes).to(device))
        mask = torch.eye(self.num_nodes, self.num_nodes).bool().to(device)
        adj_FC.masked_fill_(mask, 0)  # 对角线填充0

        # matrix = [adj_FC, adj_cos, adj_parameter, adj_knn]
        # adj = self.compute_new_matrix(matrix)
        adj = self.fusion(adj_FC, adj_parameter, adj_cos)

        encoder_hidden_states = self.encoder(inputs, adj)  # [1, 64, 1728]
        encoder_hidden_state = self.atten(encoder_hidden_states)
        self._logger.debug("Encoder complete, starting decoder")

        outputs = self.decoder(encoder_hidden_state, adj, labels, batches_seen=batches_seen)  # [2, 64, 55]
        # output.shape = [horizen, batch_size, n_sensors]
        self._logger.debug("Decoder complete")
        if batches_seen == 0:
            # self._logger.info('seq_len{}'.format(self.model_kwargs.get('seq_len')))
            self._logger.info("Total trainable parameters {}".format(count_parameters(self)))

        # output.shape = [horizen, batch_size, n_sensors]
        self._logger.debug("Decoder complete")
        if batches_seen == 0:
            self._logger.info("Total trainable parameters {}".format(count_parameters(self)))
        return outputs, adj_FC, adj_cos, y.softmax(-1)[:, 0].clone().reshape(self.num_nodes, -1), adj_knn






