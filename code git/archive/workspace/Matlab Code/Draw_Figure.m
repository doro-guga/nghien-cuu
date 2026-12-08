adj = load('<LOCAL_PATH>')

%%
% Given edge list
numNodesFirstGraph = 17;

adjacencyFirstGraph = adj.curadjacencyMatrix;
adjacencyFirstGraph = adjacencyFirstGraph + speye(size(adjacencyFirstGraph));

A = full(adjacencyFirstGraph);

G = graph(adjacencyFirstGraph);

% Plot the graph
figure;
plot(G, 'Layout', 'force', 'MarkerSize', 10);

% Add labels to the nodes
%nodeLabels = arrayfun(@num2str, 1:13, 'UniformOutput', false);
text(G.XData, G.YData, 'FontSize', 8, 'FontWeight', 'bold', 'HorizontalAlignment', 'center');

% Add title and axis labels
title('Graph Visualization');
xlabel('X-axis');
ylabel('Y-axis');