clear;clc;
addpath('C:\Program Files\MATLAB\miditoolbox\miditoolbox');
midi_data1= readmidi('1.mid');
midi_data2= readmidi('2.mid');
midi_data4= readmidi('4.mid');
midi_data6= readmidi('6.mid');
midi_data7= readmidi('7.mid');
midi_data8= readmidi('8.mid');
midi_data = {midi_data7, midi_data8,midi_data4, midi_data6,midi_data2,midi_data1};

[out_size,nothing] = size(midi_data1);
generated = generate(midi_data,out_size);

outputs = midi_data1;
outputs(:, [4,2]) = generated;

figure('Name','原始乐谱可视化');
pianoroll(outputs)
title('原始乐曲钢琴卷帘视图');

writemidi(outputs,'out.mid');

function gen = generate(midi_data,out_size)

    MuiscCnt = length(midi_data);
    data = cell(1, MuiscCnt);

    for k = 1:MuiscCnt
        current_data = midi_data{k}(:, [4, 2]);
        input_size = size(current_data,1);
        for i = 1:input_size
            current_data(i,1) = round_to_scale(current_data(i,1));
            current_data(i,2) = quantize_duration(current_data(i,2));
        end
        current_data = current_data(current_data(:, 2) <= 0.7, :);
        data{k} = current_data;
    end

    all_mins = cellfun(@(x) min(x), data, 'UniformOutput', false);
    all_mins = vertcat(all_mins{:});
    data_min = min(all_mins, [], 1);

    all_maxs = cellfun(@(x) max(x), data, 'UniformOutput', false);
    all_maxs = vertcat(all_maxs{:});
    data_max = max(all_maxs, [], 1);

    for k = 1:MuiscCnt
        data{k} = (data{k} - data_min) ./ (data_max - data_min);
    end

    N = 16;
    Xs = cell(1, MuiscCnt);
    Ys = cell(1, MuiscCnt);

    for k = 1:MuiscCnt
        current_data = data{k};
        samples = size(current_data, 1) - N;
        if samples <= 0
            Xs{k} = [];
            Ys{k} = [];
            continue;
        end
        input_size = N * size(current_data, 2);
        X = zeros(input_size, samples);
        Y = zeros(size(current_data, 2), samples);
        for i = 1:samples
            X(:, i) = reshape(current_data(i:i+N-1, :)', [], 1);
            Y(:, i) = current_data(i+N, :)';
        end
        Xs{k} = X;
        Ys{k} = Y;
    end
    
    current_seq = reshape(data{MuiscCnt}(1:N, :)', [], 1);
    net = feedforwardnet([1024,256,64],'trainrp');
    net.layers{1}.transferFcn = 'tansig';
    net.layers{2}.transferFcn = 'tansig';
    net.layers{3}.transferFcn = 'logsig';
    net.layers{end}.transferFcn = 'purelin';
    net.divideFcn = 'dividetrain';
    net.trainParam.epochs = 3000;
    net.trainParam.max_fail = 10;
    net.divideParam.trainRatio = 0.8;
    net.divideParam.valRatio = 0.1;
    net.divideParam.testRatio = 0.1;
    net.performParam.regularization = 0.02;

    for k = 1:MuiscCnt
        if ~isempty(Xs{k}) && ~isempty(Ys{k})
            net = train(net, Xs{k}, Ys{k});
        end
    end

    generated = [];
    current_seq = reshape(data{MuiscCnt}(1:N, :)', [], 1);


    for i = 1:out_size
        next_note = net(current_seq);


        next_note_real = next_note .* (data_max' - data_min') + data_min';
        generated = [generated; next_note_real'];

        noise_level = 0.02;
        next_note = next_note + noise_level * randn(size(next_note));

        current_matrix = reshape(current_seq, 2, [])';
        current_matrix = [current_matrix(2:end, :); next_note'];
        current_seq = reshape(current_matrix', [], 1);
    end

    generated(:, 1) = round(generated(:,1));

    for i = 1:out_size
        generated(i,1) = round_to_scale(generated(i,1));
        generated(i,2) = quantize_duration(generated(i,2));
    end

    last_pitch = generated(end-1, 1);
    this_pitch = generated(end, 1);
    if abs(this_pitch - last_pitch) > 12
        generated(end, 1) = last_pitch + sign(this_pitch - last_pitch) * 12;
    end

    gen = generated;
end


function pitch = round_to_scale(pitch)
    scale1 = [60, 62, 64, 65, 67, 69, 71, 72];
    scale2 = [62, 64, 65, 67, 69, 71, 72] + 12;
    scale3 = [60, 62, 64, 65, 67, 69, 71] - 12;
    scale4 = [60, 62, 64, 65, 67, 69, 71] - 24;
    scale5 = [60, 62, 64, 65, 67, 69, 71] - 36;
    scale = [scale5,scale4,scale3,scale1,scale2];
    [~, idx] = min(abs(scale - pitch));
    pitch = scale(idx);
end

function dur = quantize_duration(dur)
    allowed = [0.25, 0.5, 1.0, 2.0];
    [~, idx] = min(abs(allowed - dur));
    dur = allowed(idx);
end