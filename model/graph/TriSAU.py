import os
import pickle
import random
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from base.graph_recommender import GraphRecommender
from util.sampler import next_batch_pairwise
from base.torch_interface import TorchGraphInterface
import scipy.sparse as sp


class TriSAU(GraphRecommender):
    def __init__(self, conf, training_set, test_set):
        super(TriSAU, self).__init__(conf, training_set, test_set)
        config = self.config['TriSAU']
        self.initial_embedding = bool(int(config['initial_embedding']))
        self.unique = bool(int(config['unique']))

        self.n_layers = int(config['n_layers'])
        self.sim_user = int(config['sim_user'])
        self.sim_item = int(config['sim_item'])
        self.gamma = float(config['gamma'])
        self.beta = float(config['beta'])

        print(f"TriSAU=('n_layers': {self.n_layers}, 'sim_user': {self.sim_user},'sim_item': {self.sim_item},"
              f"'gamma': {self.gamma}, 'beta': {self.beta})")
        self.user_user_similarity_dict = self.build_user_user_similarity(self.data.ui_adj, self.sim_user)
        self.user_indices, self.similar_user_indices = self.extract_similarity_pairs(self.user_user_similarity_dict)
        self.item_item_similarity_dict = self.build_item_item_similarity(self.data.ui_adj, self.sim_item)
        self.item_indices, self.similar_item_indices = self.extract_similarity_pairs(self.item_item_similarity_dict)
        self.model = LGCN_Encoder(self.data, self.emb_size, self.n_layers, self.initial_embedding)

    def train(self):
        model = self.model.cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lRate)
        for epoch in range(self.maxEpoch):
            for n, batch in enumerate(next_batch_pairwise(self.data, self.batch_size)):
                user_idx, pos_idx, _ = batch

                rec_user_emb, rec_item_emb = model()
                user_emb, pos_item_emb = rec_user_emb[user_idx], rec_item_emb[pos_idx]
                align_loss = self.get_align_loss(user_emb, pos_item_emb)

                if self.unique:
                    unique_user_idx = torch.unique(torch.Tensor(user_idx).type(torch.long))
                    unique_pos_idx = torch.unique(torch.Tensor(pos_idx).type(torch.long))
                    unique_user_emb = rec_user_emb[unique_user_idx]
                    unique_pos_item_emb = rec_item_emb[unique_pos_idx]
                    uniform_loss = self.gamma * (self.get_uniform_loss(unique_user_emb) +
                                                 self.get_uniform_loss(unique_pos_item_emb)) / 2
                else:
                    uniform_loss = self.gamma * (self.get_uniform_loss(user_emb) +
                                                 self.get_uniform_loss(pos_item_emb)) / 2

                batch_loss = align_loss + uniform_loss
                # Backward and optimize
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()
                if n % 100 == 0 and n > 0:
                    print('main: training:', epoch + 1, 'batch', n, 'align_loss:', align_loss.item(),
                          'uniform_loss:', uniform_loss.item())

            for n, batch in enumerate(self.next_batch_similar_entity(self.user_indices, self.similar_user_indices)):
                batch_user1, batch_user2 = batch

                rec_user_emb, rec_item_emb = model()
                sim_user1_emb, sim_user2_emb = rec_user_emb[batch_user1], rec_user_emb[batch_user2]
                sim_user_align_loss = self.get_align_loss(sim_user1_emb, sim_user2_emb) * self.beta

                if self.unique:
                    unique_user1_idx = torch.unique(torch.Tensor(batch_user1).type(torch.long))
                    unique_user2_idx = torch.unique(torch.Tensor(batch_user2).type(torch.long))
                    unique_user1_emb = rec_user_emb[unique_user1_idx]
                    unique_user2_emb = rec_user_emb[unique_user2_idx]
                    sim_user_uniform_loss = (self.gamma * (self.get_uniform_loss(unique_user1_emb) +
                                                      self.get_uniform_loss(unique_user2_emb)) / 2) * self.beta
                else:
                    sim_user_uniform_loss = (self.gamma * (self.get_uniform_loss(sim_user1_emb) +
                                                      self.get_uniform_loss(sim_user2_emb)) / 2) * self.beta

                batch_loss = sim_user_align_loss + sim_user_uniform_loss
                # Backward and optimize
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()
                if n % 10 == 0 and n > 0:
                    print('similar_user: training:', epoch + 1, 'batch', n, 'sim_user_align_loss:',
                          sim_user_align_loss.item(), 'sim_user_uniform_loss:', sim_user_uniform_loss.item())

            for n, batch in enumerate(self.next_batch_similar_entity(self.item_indices, self.similar_item_indices)):
                batch_item1, batch_item2 = batch

                rec_user_emb, rec_item_emb = model()
                sim_pos_item1_emb, sim_pos_item2_emb = rec_item_emb[batch_item1], rec_item_emb[batch_item2]
                sim_item_align_loss = self.get_align_loss(sim_pos_item1_emb, sim_pos_item2_emb) * self.beta

                if self.unique:
                    unique_sim_pos1_idx = torch.unique(torch.Tensor(batch_item1).type(torch.long))
                    unique_sim_pos2_idx = torch.unique(torch.Tensor(batch_item2).type(torch.long))
                    unique_sim_pos1_emb = rec_item_emb[unique_sim_pos1_idx]
                    unique_sim_pos2_emb = rec_item_emb[unique_sim_pos2_idx]
                    sim_item_uniform_loss = (self.gamma * (self.get_uniform_loss(unique_sim_pos1_emb) +
                                                      self.get_uniform_loss(unique_sim_pos2_emb)) / 2) * self.beta
                else:
                    sim_item_uniform_loss = (self.gamma * (self.get_uniform_loss(sim_pos_item1_emb) +
                                                      self.get_uniform_loss(sim_pos_item2_emb)) / 2) * self.beta

                batch_loss = sim_item_align_loss + sim_item_uniform_loss
                # Backward and optimize
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()
                if n % 10 == 0 and n > 0:
                    print('similar_item: training:', epoch + 1, 'batch', n, 'sim_item_align_loss:',
                          sim_item_align_loss.item(), 'sim_item_uniform_loss:', sim_item_uniform_loss.item())

            with torch.no_grad():
                self.user_emb, self.item_emb = model()
            self.fast_evaluation(epoch)
        self.user_emb, self.item_emb = self.best_user_emb, self.best_item_emb

    def get_align_loss(self, embedding1, embedding2, alpha=2):
        embedding1 = F.normalize(embedding1, dim=-1)
        embedding2 = F.normalize(embedding2, dim=-1)
        return torch.mean((embedding1 - embedding2).norm(p=2, dim=1).pow(alpha))

    def get_uniform_loss(self, embedding, t=2):
        embedding = F.normalize(embedding, dim=-1)
        return torch.pdist(embedding, p=2).pow(2).mul(-t).exp().mean().log()

    def build_user_user_similarity(self, A_raw, top_k, epsilon=1e-8):
        base_path = '/'.join(self.config['training.set'].split("/")[:-1])
        cache_path = f"{base_path}/user_sim_dict_{top_k}.pkl"

        if os.path.exists(cache_path):
            with open(cache_path, 'rb') as f:
                user_sim_dict = pickle.load(f)
            print(f"[✓] Load the user similarity dictionary from {cache_path}")
            return user_sim_dict

        if os.path.exists(f"{base_path}/user_user_similarity.pkl"):
            with open(f"{base_path}/user_user_similarity.pkl", 'rb') as f:
                S = pickle.load(f)
        else:
            R = A_raw[:self.data.user_num, self.data.user_num:]
            G = R.dot(R.T).tocoo()
            g = np.array(G.sum(axis=1)).flatten()

            rows, cols, data = [], [], []
            print("[*] Computing user-user similarity...")
            for u, v, guv in tqdm(zip(G.row, G.col, G.data), total=G.nnz):
                if u == v or g[u] == 0 or g[v] == 0:
                    continue
                sim = guv / max(g[u] - guv, epsilon) * np.sqrt(g[u] / (g[v] + epsilon))
                rows.append(u)
                cols.append(v)
                data.append(sim)

            S = sp.csr_matrix((data, (rows, cols)), shape=(self.data.user_num, self.data.user_num))
            with open(f"{base_path}/user_user_similarity.pkl", 'wb') as f:
                pickle.dump(S, f)

        user_sim_dict = {}
        print("[*] Building top-K similar users for each user...")
        for u in tqdm(range(self.data.user_num)):
            row = S.getrow(u)
            if row.nnz == 0:
                user_sim_dict[u] = []
                continue
            top_indices = row.indices[np.argsort(-row.data)[:top_k]]
            user_sim_dict[u] = top_indices.tolist()

        with open(cache_path, 'wb') as f:
            pickle.dump(user_sim_dict, f)
        print(f"[✓]Saved the user similarity dictionary to {cache_path}")
        return user_sim_dict

    def build_item_item_similarity(self, A_raw, top_k, epsilon=1e-8):
        base_path = '/'.join(self.config['training.set'].split("/")[:-1])
        cache_path = f"{base_path}/item_sim_dict_{top_k}.pkl"
        if os.path.exists(cache_path):
            with open(cache_path, 'rb') as f:
                item_sim_dict = pickle.load(f)
            print(f"[✓] Load the item similarity dictionary from {cache_path}")
            return item_sim_dict

        if os.path.exists(f"{base_path}/item_item_similarity.pkl"):
            with open(f"{base_path}/item_item_similarity.pkl", 'rb') as f:
                S = pickle.load(f)
        else:
            R = A_raw[:self.data.user_num, self.data.user_num:]  # (U, I)
            G = R.T.dot(R).tocoo()

            g = np.array(G.sum(axis=1)).flatten()
            rows, cols, data = [], [], []

            print("[*] Computing item-item similarity...")
            for i, j, gij in tqdm(zip(G.row, G.col, G.data), total=G.nnz):
                if i == j or g[i] == 0 or g[j] == 0:
                    continue
                sim = gij / max(g[i] - gij, epsilon) * np.sqrt(g[i] / (g[j] + epsilon))
                rows.append(i)
                cols.append(j)
                data.append(sim)

            S = sp.csr_matrix((data, (rows, cols)), shape=(self.data.item_num, self.data.item_num))
            with open(f"{base_path}/item_item_similarity.pkl", 'wb') as f:
                pickle.dump(S, f)

        item_sim_dict = {}
        print("[*] Building top-K similar items for each item...")
        for i in tqdm(range(self.data.item_num)):
            row = S.getrow(i)
            if row.nnz == 0:
                item_sim_dict[i] = []
                continue
            top_indices = row.indices[np.argsort(-row.data)[:top_k]]
            item_sim_dict[i] = top_indices.tolist()

        with open(cache_path, 'wb') as f:
            pickle.dump(item_sim_dict, f)
        print(f"[✓] Saved the item similarity dictionary to {cache_path}")

        return item_sim_dict

    def extract_similarity_pairs(self, similarity_dict):
        indices = []
        similar_indices = []
        for entity, similar_entities in similarity_dict.items():
            indices.extend([entity] * len(similar_entities))
            similar_indices.extend([s for s in similar_entities])
        if len(indices) == 0:
            return indices, similar_indices
        pairs = list(zip(indices, similar_indices))
        random.shuffle(pairs)
        return map(list, zip(*pairs))

    def next_batch_similar_entity(self, *arrays):
        for i in range(0, len(arrays[0]), self.batch_size):
            yield tuple(array[i: i + self.batch_size] for array in arrays)

    def save(self):
        with torch.no_grad():
            self.best_user_emb, self.best_item_emb = self.model.forward()

    def predict(self, u):
        u = self.data.get_user_id(u)
        score = torch.matmul(self.user_emb[u], self.item_emb.transpose(0, 1))
        return score.cpu().numpy()


class LGCN_Encoder(nn.Module):
    def __init__(self, data, emb_size, n_layers, initial_embedding):
        super(LGCN_Encoder, self).__init__()
        self.data = data
        self.latent_size = emb_size
        self.layers = n_layers
        self.initial_embedding = initial_embedding
        self.norm_adj = data.norm_adj
        self.embedding_dict = self._init_model()
        self.sparse_norm_adj = TorchGraphInterface.convert_sparse_mat_to_tensor(self.norm_adj).cuda()

    def _init_model(self):
        initializer = nn.init.xavier_uniform_
        embedding_dict = nn.ParameterDict({
            'user_emb': nn.Parameter(initializer(torch.empty(self.data.user_num, self.latent_size))),
            'item_emb': nn.Parameter(initializer(torch.empty(self.data.item_num, self.latent_size))),
        })
        return embedding_dict

    def forward(self):
        ego_embeddings = torch.cat([self.embedding_dict['user_emb'], self.embedding_dict['item_emb']], 0)
        if self.initial_embedding:
            all_embeddings = [ego_embeddings]
        else:
            all_embeddings = []

        for k in range(self.layers):
            ego_embeddings = torch.sparse.mm(self.sparse_norm_adj, ego_embeddings)
            all_embeddings += [ego_embeddings]
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = torch.mean(all_embeddings, dim=1)
        user_all_embeddings = all_embeddings[:self.data.user_num]
        item_all_embeddings = all_embeddings[self.data.user_num:]
        return user_all_embeddings, item_all_embeddings
