import torch

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import numpy as np

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

import plotly

import plotly.graph_objs as go

def plot_embedding_2d(matrix, words=None):
    """
    matrix : (n_words, embedding_dim)
    words : (n_words,)
    """
    rows, cols = 1, 1
    figsize = (10, 5)
    figsize=(cols*figsize[0], rows*figsize[1])
    fig = plt.figure(figsize=figsize)

    ax = fig.add_subplot(rows, cols, 1)

    # Assuming 'matrix' is your embeddings matrix and 'words' is the list of word tokens
    pca = PCA(n_components=2)
    vis_dims = pca.fit_transform(matrix)*1.0 # (n_words, 2)

    n_words = matrix.shape[0] if words is None else len(words) 

    # Generate a sequence of numbers to use for color mapping, then map to a colormap
    colors = plt.cm.viridis(np.linspace(0, 1, n_words))
    color_indices = np.linspace(0, 1, n_words)  # For colorbar mapping

    # Create a scatter plot for the color bar reference
    sc = ax.scatter(vis_dims[:, 0], vis_dims[:, 1], c=color_indices, cmap='viridis')

    if words is not None :
        for i in range(vis_dims.shape[0]):
            ax.text(vis_dims[i, 0], vis_dims[i, 1], words[i], ha='right', va='bottom')

    # Adding a color bar
    cbar = plt.colorbar(sc, ax=ax)
    #cbar.set_label('Index Gradient')

    plt.axis('equal')
    plt.tight_layout()
    plt.axis('off')
    plt.show()

def plot_embedding_3d(matrix, words=None):
    """
    matrix : (n_words, embedding_dim)
    words : (n_words,)
    """
    rows, cols = 1, 1
    figsize = (10, 5)
    figsize=(cols*figsize[0], rows*figsize[1])
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(rows, cols, 1, projection='3d')

    pca = PCA(n_components=3)
    vis_dims = pca.fit_transform(matrix)*1.0 # (n_words, 3)

    n_words = matrix.shape[0] if words is None else len(words) 

    # Generate a sequence of numbers to use for color mapping, then map to a colormap
    colors = plt.cm.viridis(np.linspace(0, 1, n_words))
    color_indices = np.linspace(0, 1, n_words)  # For colorbar mapping
    
    # Create a scatter plot for the color bar reference
    sc = ax.scatter(vis_dims[:, 0], vis_dims[:, 1], vis_dims[:, 2], c=color_indices, cmap='viridis')

    if words is not None :
        for i in range(vis_dims.shape[0]):
            ax.text(vis_dims[i, 0], vis_dims[i, 1], vis_dims[i, 2], words[i], ha='right', va='bottom')

    # Adding a color bar
    cbar = fig.colorbar(sc, ax=ax)
    #cbar.set_label('Index Gradient')

    plt.tight_layout()
    plt.show()

def get_animation(all_models, get_embedding, all_steps, train_accs=None, test_accs=None, n_comp=2, words=None) :

    """
    ani = get_animation(all_models, all_steps, train_accs, test_accs, n_comp, words=None)
    # To display in Jupyter Notebook
    from IPython.display import HTML
    HTML(ani.to_jshtml())

    # Or save to a file
    #ani.save(f'embeddings_evolution_{n_comp}d.mp4', writer='ffmpeg')
    """

    all_steps_step_index = {k:v for v, k in enumerate(all_steps)}
    candidates = np.array(list(all_steps_step_index.keys()))

    if words is None : 
        model = all_models[list(all_models.keys())[0]]
        matrix = get_embedding(model) 
        #words = [str(i) for i in range(matrix.shape[0])]

    n_words = matrix.shape[0] if words is None else len(words) 

    def update_plot(step):

        #print(f"step = {step} : {len(all_models)}")
        
        # Clear current axes
        ax.clear()

        # Select model for the current epoch
        model = all_models[step]

        # Compute embeddings matrix for the current model
        matrix = get_embedding(model) 

        #if words is None : words = [str(i) for i in range(matrix.shape[0])]

        # Compute PCA for visualization
        pca = PCA(n_components=n_comp)
        vis_dims = pca.fit_transform(matrix) * 2

        # Create a scatter plot for the current epoch
        if n_comp==2:
            sc = ax.scatter(vis_dims[:, 0], vis_dims[:, 1], c=color_indices, cmap='viridis')
            
            if words is not None :
                for i in range(vis_dims.shape[0]):
                    ax.text(vis_dims[i, 0], vis_dims[i, 1], words[i], ha='right', va='bottom')

            plt.axis('equal')
            plt.tight_layout()
            plt.axis('off')

        if n_comp==3:
            sc = ax.scatter(vis_dims[:, 0], vis_dims[:, 1], vis_dims[:, 2], c=color_indices, cmap='viridis')

            if words is not None :
                for i in range(vis_dims.shape[0]):
                    ax.text(vis_dims[i, 0], vis_dims[i, 1], vis_dims[i, 2], words[i], ha='right', va='bottom')

            # Adjust the view angle if needed
            ax.view_init(elev=20., azim=134)

            plt.tight_layout()

        title = f'Step: {step}'
        # Find the closest checkpoint step with acc compute
        closest = candidates[np.abs(candidates - step).argmin()]
        index = all_steps_step_index[closest]
        if train_accs is not None:
            try :
                train_acc = train_accs[index]
                title += f', train_acc : {round(train_acc, 2)}'
            except IndexError :
                pass
        if test_accs is not None:
            try :
                val_acc = test_accs[index]
                title += f', val_acc : {round(val_acc, 2)}'
            except IndexError :
                pass
        ax.set_title(title, loc='left', y=0.95, fontsize=14, style='italic')

        return sc,

    # Setup figure and axis
    if n_comp==2:
        fig, ax = plt.subplots(figsize=(10, 5))
    if n_comp==3:
        fig = plt.figure(figsize=(10, 5))
        ax = fig.add_subplot(111, projection='3d')

    # After creating the fig and ax objects, and before entering the animation loop
    fig.subplots_adjust(top=0.85)  # Adjust this value as needed to provide space for the title

    
    color_indices = np.linspace(0, 1, n_words)  # Assuming words length is consistent

    # Create FuncAnimation
    ani = FuncAnimation(fig, update_plot, frames=sorted(all_models.keys()), blit=True if n_comp==2 else False, interval=500)

    return ani

# Adapted from https://towardsdatascience.com/visualizing-word-embedding-with-pca-and-t-sne-961a692509f5

def display_pca_scatterplot(p, word_vectors=None, words=None, dim=3, pca = True, perplexity = 0, learning_rate = 0, iteration = 0,
                            title = None, show = True, return_data = False):

    assert dim in [2,3]
    words = torch.arange(p)
    w = word_vectors
    word_vectors = w.numpy()
    if words is None : words = words.cpu().tolist()
    if w.size(1) > dim and w.size(0) != 1:
        if pca :
            data_dim = PCA(random_state=0).fit_transform(word_vectors)[:,:dim]
        else :
            data_dim = TSNE(n_components = dim, random_state=0, perplexity = perplexity, learning_rate = learning_rate,
                            n_iter = iteration).fit_transform(word_vectors)[:,:dim]
    else :
        dim = w.size(0)
        data_dim = word_vectors
        if w.size(0) == 1 :
            p = w.size(1)
            words = torch.arange(p).tolist()
            dim = 2
    if return_data : return data_dim, words
    data = []
    for i in range(p):
        if dim==3 :
            trace = go.Scatter3d(
                x = data_dim[i:i+1,0],
                y = data_dim[i:i+1,1],
                z = data_dim[i:i+1,2],
                text = words[i],
                name = str(words[i]),
                textposition = "top center",
                textfont_size = 20,
                mode = 'markers+text',
                marker = {'size': 10, 'opacity': 0.8, 'color': 2}
            )
        else :
            trace = go.Scatter(
            #trace = go.Contour(
                x = data_dim[i:i+1,0],
                y = data_dim[i:i+1,1],
                text = words[i],
                name = str(words[i]),
                textposition = "top center",
                textfont_size = 20,
                mode = 'markers+text',
                marker = {'size': 10, 'opacity': 0.8, 'color': 2}
            )

        data.append(trace)

    if dim==3 :
        trace_input = go.Scatter3d(
            x = data_dim[p:,0],
            y = data_dim[p:,1],
            z = data_dim[p:,2],
            text = words[p:],
            name = 'input words',
            textposition = "top center",
            textfont_size = 20,
            mode = 'markers+text',
            marker = {'size': 10, 'opacity': 1, 'color': 'black'},
            #title="Manually Specified Labels"
          )
    else :
        trace_input = go.Scatter(
        #trace_input = go.Contour(
            x = data_dim[p:,0],
            y = data_dim[p:,1],
            text = words[p:],
            name = 'input words',
            textposition = "top center",
            textfont_size = 20,
            mode = 'markers+text',
            marker = {'size': 10, 'opacity': 1, 'color': 'black'},
            #title="Manually Specified Labels"
          )

    data.append(trace_input)

    # Configure the layout
    layout = go.Layout(
        margin = {'l': 0, 'r': 0, 'b': 0, 't': 0},

        #showlegend=True,
        showlegend=False,

        legend=dict(
        x=1,
        y=0.5,
        font=dict(
            family="Courier New",
            size=25,
            color="black"
        )),
        font = dict(
            family = " Courier New ",
            size = 15),
        autosize = False,
        #width = 1000,
        #height = 1000,
        width = 500,
        height = 400
        )

    plot_figure = go.Figure(data = data, layout = layout)

    if title is not None :
        plot_figure.update_layout(
            #title=title,
            xaxis_title=title,
            #yaxis_title="Y Axis Title",
            #legend_title="Legend Title",
            font=dict(
                family="Courier New, monospace",
                size=18,
                color="RebeccaPurple"
            )
        )

        # plot_figure.update_layout(
        #   title={
        #     'text': title,
        #     'y':0.9,
        #     'x':0.5,
        #     #'xanchor': 'center',
        #     #'yanchor': 'top'
        #     }
        #   )

    if show : plot_figure.show()

    return plot_figure


#######################################################

