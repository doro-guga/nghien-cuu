function [features, adjacency, numNodes, target] = preprocessMiniBatch4Full(featureData, adjacencyData, targetData)
    adjacency = sparse([]);
    features = [];
    numNodes = [];
    target = [];

    if nargin > 2
        target = [];

        for i = 1:numel(adjacencyData)
            numNodesInGraph = 15; %Doi subset thi phai doi lai so dinh tuong ung
            numNodes = [numNodes; numNodesInGraph];

            % validIdx = 1:numNodesInGraph; Cai nay khong dung, vo li

            %validIdx = any(featureData{i}, 2);

            tmpFeatures = featureData{i}(: , :);
            tmpAdjacency = adjacencyData{i}(: , :);
            tmpTarget = zeros(1, size(targetData{i}, 2)); %o thu 2

            % Adjacency value != 0 => 1; 0 => 0
            tmpAdjacency(tmpAdjacency ~= 0) = 1;

            % Moi do thi chi co 1 label cho ca do thi
            tmpTarget(1, :) = targetData{i};
            
            % Adjust adjacency matrix (adding self-loops)
            tmpAdjacency = tmpAdjacency + eye(size(tmpAdjacency));

            adjacency = blkdiag(adjacency, tmpAdjacency);
            features = [features; tmpFeatures];
            target = [target; tmpTarget];
        end
    end
end
