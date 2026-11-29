function prof_pairwise_shuffle
% Answer the professor's checks on one gray-screen session.
%
% 1. Pairwise correlation of neuron 1 and neuron 2 in every sliding window,
%    plotted against each neuron and against running speed.
% 2. Same-mouse control: train on an 80% time block whose correlation
%    matrices have been row-shuffled, test on the remaining 20% unshuffled.
% 3. Ask whether a shuffled matrix is still an indicator of motion.
%
%   MOTION_SESSION=SS048/2015-11-09 octave --eval "addpath('demo'); prof_pairwise_shuffle"

pkg load statistics;

repo_root = fileparts(fileparts(mfilename('fullpath')));
if isempty(repo_root)
    repo_root = pwd;
end
addpath(repo_root);
if exist('/opt/dysco/core_functions', 'dir')
    addpath('/opt/dysco/core_functions');
end
if exist('/opt/npy-matlab', 'dir')
    addpath('/opt/npy-matlab');
end
cd(repo_root);

if isempty(getenv('MOTION_SESSION'))
    setenv('MOTION_SESSION', 'SS048/2015-11-09');
end

half_window = 8;
run_threshold = 1.0;
data_loading;

wanted = getenv('MOTION_SESSION');
session = 0;
for i = 1:numel(activity_data)
    if isempty(activity_data{i})
        continue;
    end
    if ~isempty(wanted) && isempty(strfind(paths{i}, wanted))
        continue;
    end
    session = i;
    break;
end
if session == 0
    error('No loaded session matches MOTION_SESSION=%s', wanted);
end

activity = activity_data{session};
speed = interp1(running_times{session}, running_speeds{session}, ...
    activity_timestamps{session}, 'linear', 'extrap');
speed = speed(:);
fprintf('Session %s (%d samples, %d neurons)\n', paths{session}, ...
    size(activity, 1), size(activity, 2));

% File columns 1 and 2, which is the literal "neuron 1" and "neuron 2".
pair = [1, 2];
spread = var(activity, 0, 1);
[~, order] = sort(spread, 'descend');
fprintf('Column 1 variance %.3f, column 2 variance %.3f\n', spread(1), spread(2));
fprintf('Highest-variance columns: %d and %d\n', order(1), order(2));

[r12, centers] = window_pair_corr(activity(:, pair(1)), activity(:, pair(2)), half_window);
speed_w = speed(centers);
neuron1_w = window_mean(activity(:, pair(1)), half_window);
neuron2_w = window_mean(activity(:, pair(2)), half_window);

% Break the partnership: shift neuron 2 by half the recording, recompute.
shift = floor(size(activity, 1) / 2);
shifted_neuron2 = circshift(activity(:, pair(2)), shift);
[r12_shift, ~] = window_pair_corr(activity(:, pair(1)), shifted_neuron2, half_window);

fprintf('PAIR columns %d,%d | r(pairwise, speed)=%.3f\n', pair(1), pair(2), ...
    safe_corr(r12, speed_w));
fprintf('PAIR after shifting neuron 2 by %d samples | r(pairwise, speed)=%.3f\n', ...
    shift, safe_corr(r12_shift, speed_w));

[r_hi, ~] = window_pair_corr(activity(:, order(1)), activity(:, order(2)), half_window);
fprintf('PAIR highest-variance columns %d,%d | r(pairwise, speed)=%.3f\n', ...
    order(1), order(2), safe_corr(r_hi, speed_w));

% Correlation matrix over column 1, column 2, and the most variable cells.
matrix_neurons = unique([pair, order(1:10)], 'stable');
fprintf('Matrix neurons (%d): %s\n', numel(matrix_neurons), sprintf('%d ', matrix_neurons));
X = window_upper_triangle(activity(:, matrix_neurons), half_window);
mean_abs = mean(abs(X), 2);
fprintf('MATRIX mean |off-diagonal| vs speed r=%.3f\n', safe_corr(mean_abs, speed_w));
mean_abs_shift = circshift(mean_abs, floor(numel(mean_abs) / 3));
fprintf('MATRIX after time-shifting the matrices vs speed r=%.3f\n', ...
    safe_corr(mean_abs_shift, speed_w));

y = double(speed_w > run_threshold);
n = numel(y);
cut = floor(0.8 * n);
gap = 2 * half_window;
train = (1:(cut - gap))';
test = ((cut + gap):n)';
fprintf('Split: train %d windows (first 80%% minus gap), test %d windows (last 20%%)\n', ...
    numel(train), numel(test));
fprintf('Test base rate P(running)=%.3f\n', mean(y(test)));

intact = logistic_scores(X, y, train, test);
rng(7);
train_perm = train(randperm(numel(train)));
X_shuf = X;
X_shuf(train, :) = X(train_perm, :);
shuffled = logistic_scores(X_shuf, y, train, test);

fprintf('INTACT 80/20 | acc=%.3f balanced=%.3f r(score, speed on test)=%.3f\n', ...
    intact.accuracy, intact.balanced, intact.r_speed);
fprintf('TRAIN shuffled matrices, TEST original | acc=%.3f balanced=%.3f r(score, speed on test)=%.3f\n', ...
    shuffled.accuracy, shuffled.balanced, shuffled.r_speed);
if shuffled.balanced <= 0.55 && abs(shuffled.r_speed) < 0.1
    fprintf('SHUFFLED_STILL_INDICATES no\n');
else
    fprintf('SHUFFLED_STILL_INDICATES yes\n');
end

out_png = getenv('MOTION_CHECK_PNG');
if isempty(out_png)
    out_png = '/tmp/prof_pairwise_shuffle.png';
end
save_figure(out_png, speed_w, neuron1_w, neuron2_w, r12, r12_shift, pair, intact, shuffled);
fprintf('Figure: %s\n', out_png);
end

function [rseries, centers] = window_pair_corr(x, y, half_window)
    x = x(:);
    y = y(:);
    n = numel(x) - 2 * half_window;
    rseries = zeros(n, 1);
    for t = 1:n
        a = x(t:(t + 2 * half_window));
        b = y(t:(t + 2 * half_window));
        rseries(t) = safe_corr(a, b);
    end
    centers = ((half_window + 1):(half_window + n))';
end

function mu = window_mean(x, half_window)
    x = x(:);
    n = numel(x) - 2 * half_window;
    mu = zeros(n, 1);
    for t = 1:n
        mu(t) = mean(x(t:(t + 2 * half_window)));
    end
end

function X = window_upper_triangle(activity, half_window)
    n_neurons = size(activity, 2);
    n = size(activity, 1) - 2 * half_window;
    mask = triu(true(n_neurons), 1);
    n_pairs = sum(mask(:));
    X = zeros(n, n_pairs);
    for t = 1:n
        segment = activity(t:(t + 2 * half_window), :);
        C = corrcoef(segment);
        C(~isfinite(C)) = 0;
        X(t, :) = C(mask);
    end
end

function result = logistic_scores(X, y, train, test)
    mu = mean(X(train, :), 1);
    sigma = std(X(train, :), 0, 1);
    sigma(sigma < 1e-8) = 1;
    Xz = (X - mu) ./ sigma;
    Xtr = Xz(train, :);
    ytr = y(train);
    Xd = [ones(size(Xtr, 1), 1), Xtr];
    beta = zeros(size(Xd, 2), 1);
    for iter = 1:25
        eta = max(min(Xd * beta, 20), -20);
        p = 1 ./ (1 + exp(-eta));
        w = max(p .* (1 - p), 1e-4);
        z = eta + (ytr - p) ./ w;
        XtW = Xd' .* w';
        beta = (XtW * Xd + 1e-2 * eye(size(Xd, 2))) \ (XtW * z);
    end
    Xte = [ones(numel(test), 1), Xz(test, :)];
    eta = max(min(Xte * beta, 20), -20);
    prob = 1 ./ (1 + exp(-eta));
    yhat = double(prob >= 0.5);
    yte = y(test);
    result.accuracy = mean(yhat == yte);
    tpr = mean(yhat(yte == 1) == 1);
    tnr = mean(yhat(yte == 0) == 0);
    if isempty(yte(yte == 1))
        tpr = 0;
    end
    if isempty(yte(yte == 0))
        tnr = 0;
    end
    result.balanced = 0.5 * (tpr + tnr);
    result.r_speed = safe_corr(prob, yte);
end

function r = safe_corr(a, b)
    a = a(:);
    b = b(:);
    if numel(a) < 3 || std(a) < 1e-8 || std(b) < 1e-8
        r = 0;
        return;
    end
    r = corr(a, b);
    if ~isfinite(r)
        r = 0;
    end
end

function save_figure(out_png, speed_w, neuron1_w, neuron2_w, r12, r12_shift, pair, intact, shuffled)
    graphics_toolkit('gnuplot');
    figure('visible', 'off', 'position', [40 40 1000 1200]);
    L = numel(speed_w);
    t = 1:L;
    slots = {
        [0.12 0.80 0.82 0.14]
        [0.12 0.60 0.82 0.14]
        [0.12 0.40 0.82 0.14]
        [0.12 0.12 0.82 0.18]
    };

    subplot('position', slots{1});
    plot(t, speed_w, 'b', 'linewidth', 1.0);
    ylabel('Speed');
    title('Running speed at each window');
    xlim([1 L]);

    subplot('position', slots{2});
    plot(t, neuron1_w, 'k', 'linewidth', 1.0);
    hold on;
    plot(t, neuron2_w, 'r', 'linewidth', 1.0);
    ylabel('Mean dF/F');
    title(sprintf('Neuron %d (black) and neuron %d (red), mean inside each window', pair(1), pair(2)));
    xlim([1 L]);

    subplot('position', slots{3});
    plot(t, r12, 'k', 'linewidth', 1.0);
    hold on;
    plot(t, r12_shift, 'color', [0.6 0.6 0.6], 'linewidth', 1.0);
    ylabel('Pearson r');
    title('Black: real pair correlation. Gray: neuron 2 shifted by half the recording');
    xlim([1 L]);
    ylim([-1.05 1.05]);

    subplot('position', slots{4});
    bar([intact.balanced, shuffled.balanced]);
    set(gca, 'xtick', [1 2], 'xticklabel', {'Train real, test real', 'Train shuffled, test real'});
    ylabel('Balanced accuracy');
    ylim([0 1]);
    hold on;
    plot([0.5 2.5], [0.5 0.5], 'k--');
    title(sprintf('80/20 same mouse. Real balanced %.2f, shuffled-train balanced %.2f', ...
        intact.balanced, shuffled.balanced));

    out_dir = fileparts(out_png);
    if ~isempty(out_dir) && exist(out_dir, 'dir') ~= 7
        mkdir(out_dir);
    end
    print(out_png, '-dpng', '-r110');
    close all;
end
