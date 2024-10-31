Considering the embedding dimension $E$ and a batch size of one, we define the hidden states as the sequences of the extracted features $\{h_t\in\mathbb{R}^E|t=1,...,T\}$. Then, for each hidden state $h_t$ we calculate its weight as described in Equation:

$$w_t = \frac{\exp\left(\cfrac{h_t^\top u}{\sqrt{E}}\right)}{\sum_{i=1}^T\exp\left(\cfrac{h_i^\top u}{\sqrt{E}}\right)}$$


where $u\in\mathbb{R}^E$ is a trainable parameter initialized with the Xavier initialization \cite{pmlr-v9-glorot10a} and $w_t$ is the weight associated at the hidden vector $h_t$. Then, the pooled representation of the hidden vector is calculated using Equation \eqref{eq:weighted-sum}.

    $$c = \sum_{t=1}^{T} w_t h_t$$


The vector $c$ encapsulates the relevant information of the features extracted in the text and speech systems. This approach is computationally more efficient compared to the general Attention mechanism, where the key, query, and values are calculated.  This characteristic is especially convenient for this system due to the scarce data provided. Figure \ref{fig:attention-pooling} demonstrates graphically the functioning of the attention pooling mechanism. 