function check_motion_state
% Check whether a sliding-window neuron correlation map tracks motion state.
%
% Uses this repo's compute_eigenvectors_sliding_corr_modified together with
% the DySCo measures (norm, entropy, reconfiguration speed). The session is
% the first recording data_loading.m can read. If those files are absent, a
% synthetic population with a known running drive is used instead.
%
% A second population keeps the same running trace but drops the shared
% drive, so the correlation map is no longer motion-locked. That is a
% negative control, not a model of disease or ageing.
%
%   octave --no-gui --no-window-system --eval "addpath('demo'); check_motion_state"

pkg load statistics;

repo_root = fileparts(fileparts(mfilename('fullpath')));
if isempty(repo_root)
    repo_root = pwd;
end
addpath(repo_root);
data_cwd = getenv('MOTION_DATA_CWD');
if ~isempty(data_cwd)
    cd(data_cwd);
else
    cd(repo_root);
end
core_rel = fullfile(fileparts(pwd), 'core_functions');
if exist(core_rel, 'dir')
    addpath(core_rel);
end
if exist('/opt/dysco/core_functions', 'dir')
    addpath('/opt/dysco/core_functions');
end
if exist('/opt/npy-matlab', 'dir')
    addpath('/opt/npy-matlab');
end

half_window_size = 8;
n_eigen = 5;
lag = 3;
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
if ~isempty(wanted) && session == 0
    error('No loaded session matches MOTION_SESSION=%s', wanted);
end

if session > 0
    source = 'loaded';
    activity = activity_data{session};
    speed = interp1(running_times{session}, running_speeds{session}, ...
        activity_timestamps{session}, 'linear', 'extrap');
    speed = speed(:);
    fprintf('Using loaded session %d: %s (%d samples, %d neurons)\n', ...
        session, paths{session}, size(activity, 1), size(activity, 2));
    fprintf('Running speed interpolated onto %d calcium timestamps (min %.3f, max %.3f)\n', ...
        numel(speed), min(speed), max(speed));
    % Public dff arrays contain NaNs. A sliding correlation cannot include
    % those samples, so real sessions use the longest contiguous finite
    % stretch of the gray-screen crop. The synthetic hello-world is finite
    % at every sample, so this leaves its 320-sample trace unchanged.
    if any(~isfinite(activity(:)))
        n_raw = size(activity, 1);
        [activity, speed] = longest_finite_stretch(activity, speed);
        fprintf('Finite gray-screen stretch: %d of %d samples\n', ...
            size(activity, 1), n_raw);
    end
    % MOTION_MAX_SAMPLES keeps a contiguous prefix of the gray-screen crop
    % when the N-by-N map at every window will not fit. Unset on the
    % synthetic hello-world, which stays at its full 320 samples.
    % MOTION_REAL_DATA=1 also applies a 1.5 GB map budget. That flag is
    % what turns a scientific miss into a report instead of an error.
    max_samples = [];
    max_samples_env = getenv('MOTION_MAX_SAMPLES');
    if ~isempty(max_samples_env)
        max_samples = str2double(max_samples_env);
    elseif strcmp(getenv('MOTION_REAL_DATA'), '1')
        n_cells = size(activity, 2);
        n_time = size(activity, 1);
        map_bytes = n_cells * n_cells * max(n_time - 2 * half_window_size, 1) * 8;
        budget = 1.5 * 1024 * 1024 * 1024;
        if map_bytes > budget && n_cells > 0
            max_samples = floor(budget / (n_cells * n_cells * 8)) + 2 * half_window_size;
        end
    end
    if ~isempty(max_samples) && ~isnan(max_samples) && max_samples >= 32 ...
            && size(activity, 1) > max_samples
        fprintf(['Contiguous gray-screen stretch: first %d of %d samples. ', ...
            'compute_eigenvectors_sliding_corr_modified stores an N-by-N map per window.\n'], ...
            max_samples, size(activity, 1));
        activity = activity(1:max_samples, :);
        speed = speed(1:max_samples);
    end
    fprintf('Analyzed stretch: %d samples x %d neurons, speed min %.3f max %.3f\n', ...
        size(activity, 1), size(activity, 2), min(speed), max(speed));
else
    source = 'synthetic';
    speed = running_speed_blocks(320, 7);
    activity = couple_population(speed, 20, 10, 7);
    fprintf('No session files found. Using a synthetic motion-locked population.\n');
end

[intact, centers] = map_features(activity, half_window_size, n_eigen, lag);
speed_w = speed(centers(1:numel(intact.reconfig)));

% Same running trace, but no neuron shares that drive.
disrupted_activity = couple_population(speed, size(activity, 2), 0, 11);
[disrupted, disrupted_centers] = map_features(disrupted_activity, half_window_size, n_eigen, lag);
disrupted_speed = speed(disrupted_centers(1:numel(disrupted.reconfig)));

y = double(speed_w > run_threshold);
intact_eval = evaluate_features(intact, y);
disrupted_eval = evaluate_features(disrupted, double(disrupted_speed > run_threshold));

fprintf('Source: %s\n', source);
fprintf('Intact map  | r(norm,speed)=%.3f r(entropy,speed)=%.3f r(reconfig,speed)=%.3f acc=%.3f shuffle=%.3f\n', ...
    intact_eval.r_norm, intact_eval.r_entropy, intact_eval.r_reconfig, intact_eval.accuracy, intact_eval.shuffle_accuracy);
fprintf('Uncoupled   | r(norm,speed)=%.3f r(entropy,speed)=%.3f r(reconfig,speed)=%.3f acc=%.3f shuffle=%.3f\n', ...
    disrupted_eval.r_norm, disrupted_eval.r_entropy, disrupted_eval.r_reconfig, disrupted_eval.accuracy, disrupted_eval.shuffle_accuracy);
aligned = min(numel(intact.norm), numel(speed_w));
fprintf('Continuous speed | r(norm,speed)=%.3f r(map_strength,speed)=%.3f\n', ...
    corr(intact.norm(1:aligned)(:), speed_w(1:aligned)(:)), ...
    corr(intact.map_strength(1:aligned)(:), speed_w(1:aligned)(:)));

passed = intact_eval.accuracy >= 0.75 ...
    && max(abs([intact_eval.r_norm, intact_eval.r_entropy, intact_eval.r_reconfig])) >= 0.40 ...
    && intact_eval.shuffle_accuracy <= 0.65 ...
    && abs(disrupted_eval.r_norm) <= abs(intact_eval.r_norm) ...
    && disrupted_eval.accuracy <= intact_eval.accuracy;

out_png = getenv('MOTION_CHECK_PNG');
if isempty(out_png)
    out_png = '/tmp/motion_state_check.png';
end
save_figure(out_png, speed_w, intact, intact_eval, disrupted, passed);
fprintf('Figure: %s\n', out_png);

% The synthetic hello-world must still fail the process when the gate
% misses. MOTION_REAL_DATA=1 reports a scientific negative and exits 0.
if passed
    fprintf('MOTION_STATE_CHECK PASS\n');
elseif strcmp(getenv('MOTION_REAL_DATA'), '1')
    fprintf('MOTION_STATE_CHECK REPORT\n');
    fprintf('Real-data gate not enforced; correlations and accuracy above are the result.\n');
else
    error('MOTION_STATE_CHECK FAIL');
end
end

function [activity, speed] = longest_finite_stretch(activity, speed)
    finite_row = all(isfinite(activity), 2);
    n = numel(finite_row);
    best_len = 0;
    best_start = 1;
    run_start = 0;
    for i = 1:(n + 1)
        good = i <= n && finite_row(i);
        if good && run_start == 0
            run_start = i;
        elseif ~good && run_start > 0
            len = i - run_start;
            if len > best_len
                best_len = len;
                best_start = run_start;
            end
            run_start = 0;
        end
    end
    if best_len < 32
        error('No contiguous finite gray-screen stretch of at least 32 samples');
    end
    i1 = best_start + best_len - 1;
    fprintf(['Contiguous finite gray-screen stretch: samples %d:%d (%d of %d). ', ...
        'Non-finite calcium samples were left out rather than imputed.\n'], ...
        best_start, i1, best_len, n);
    activity = activity(best_start:i1, :);
    speed = speed(best_start:i1);
end

function speed = running_speed_blocks(T, seed)
    rng(seed);
    speed = zeros(T, 1);
    block = 40;
    for b = 0:floor(T / block) - 1
        if mod(b, 2) == 1
            i1 = b * block + 1;
            i2 = min(T, (b + 1) * block);
            speed(i1:i2) = 8;
        end
    end
    speed = max(0, speed + 0.15 * randn(T, 1));
end

function activity = couple_population(speed, N, n_motion, seed)
    % Shared fast fluctuations, gated by running speed. A sliding-window
    % correlation only sees cofluctuation inside the window, so a flat
    % offset during a run bout is not enough.
    rng(seed);
    T = numel(speed);
    speed = speed(:);
    scale = speed / max(max(speed), eps);
    shared = randn(T, 1);
    activity = 0.35 * randn(T, N);
    for n = 1:n_motion
        gain = 1.0 + 0.3 * (n / n_motion);
        activity(:, n) = activity(:, n) + gain * scale .* shared;
    end
end

function [feat, centers] = map_features(activity, half_window_size, n_eigen, lag)
    [eigenvectors, eigenvalues, corr_maps] = compute_eigenvectors_sliding_corr_modified( ...
        activity, half_window_size, n_eigen);
    n_windows = size(eigenvalues, 2);
    reconfig = zeros(1, n_windows - lag);
    for t = 1:(n_windows - lag)
        reconfig(t) = dysco_distance(eigenvectors(:, :, t), eigenvectors(:, :, t + lag), 2);
    end
    L = numel(reconfig);
    map_strength = zeros(1, L);
    for t = 1:L
        C = corr_maps(:, :, t);
        off = C(~eye(size(C)));
        map_strength(t) = mean(abs(off));
    end
    feat.norm = dysco_norm(eigenvalues(:, 1:L), 2);
    feat.entropy = dysco_entropy(eigenvalues(:, 1:L));
    feat.reconfig = reconfig;
    feat.map_strength = map_strength;
    centers = (half_window_size + 1):(half_window_size + n_windows);
end

function result = evaluate_features(feat, labels)
    L = numel(feat.reconfig);
    y = labels(1:L);
    y = y(:);
    X = [feat.norm(:), feat.entropy(:), feat.reconfig(:), feat.map_strength(:)];
    result.r_norm = corr(feat.norm(:), y);
    result.r_entropy = corr(feat.entropy(:), y);
    result.r_reconfig = corr(feat.reconfig(:), y);

    block = 30;
    block_id = floor(((1:L)' - 1) / block);
    edge = 8;
    keep = true(L, 1);
    for b = unique(block_id)'
        idx = find(block_id == b);
        if numel(idx) > 2 * edge
            keep(idx(1:edge)) = false;
        end
    end
    test_mask = keep & mod(block_id, 2) == 1;
    train_mask = keep & mod(block_id, 2) == 0;
    result.accuracy = logistic_accuracy(X, y, train_mask, test_mask);

    rng(19);
    y_shuf = y(randperm(L));
    result.shuffle_accuracy = logistic_accuracy(X, y_shuf, train_mask, test_mask);
    result.y = y;
    result.prob = logistic_probability(X, y, train_mask);
end

function acc = logistic_accuracy(X, y, train_mask, test_mask)
    prob = logistic_probability(X, y, train_mask);
    yhat = double(prob(test_mask) >= 0.5);
    acc = mean(yhat == y(test_mask));
end

function prob = logistic_probability(X, y, train_mask)
    % Iteratively reweighted least squares. Octave's statistics package
    % does not ship glmfit.
    mu = mean(X(train_mask, :), 1);
    sigma = std(X(train_mask, :), 0, 1);
    sigma(sigma < 1e-8) = 1;
    Xz = (X - mu) ./ sigma;
    Xtr = Xz(train_mask, :);
    ytr = y(train_mask);
    Xd = [ones(size(Xtr, 1), 1), Xtr];
    beta = zeros(size(Xd, 2), 1);
    for iter = 1:30
        eta = max(min(Xd * beta, 20), -20);
        p = 1 ./ (1 + exp(-eta));
        w = max(p .* (1 - p), 1e-4);
        z = eta + (ytr - p) ./ w;
        XtW = Xd' .* w';
        beta = (XtW * Xd + 1e-3 * eye(size(Xd, 2))) \ (XtW * z);
    end
    Xall = [ones(size(Xz, 1), 1), Xz];
    eta = max(min(Xall * beta, 20), -20);
    prob = 1 ./ (1 + exp(-eta));
end

function save_figure(out_png, speed_w, intact, intact_eval, disrupted, passed)
    graphics_toolkit('gnuplot');
    figure('visible', 'off', 'position', [40 40 1000 1100]);
    L = min(numel(intact.reconfig), numel(speed_w));
    t = 1:L;
    slots = {
        [0.10 0.80 0.84 0.14]
        [0.10 0.58 0.84 0.14]
        [0.10 0.36 0.84 0.14]
        [0.10 0.12 0.84 0.14]
    };

    subplot('position', slots{1});
    plot(t, speed_w(1:L), 'b', 'linewidth', 1.2);
    ylabel('Speed');
    title('Running speed (motion state)');
    xlim([1 L]);

    subplot('position', slots{2});
    plot(t, intact.norm(1:L), 'k', 'linewidth', 1.2);
    ylabel('Norm');
    title(sprintf('Intact correlation map, DySCo norm (r=%.2f)', intact_eval.r_norm));
    xlim([1 L]);

    subplot('position', slots{3});
    plot(t, intact_eval.y(1:L), 'k', 'linewidth', 1.2);
    hold on;
    plot(t, intact_eval.prob(1:L), 'r', 'linewidth', 1.2);
    ylim([-0.05 1.05]);
    ylabel('Running');
    title(sprintf('Black true, red predicted P (accuracy %.2f, shuffle %.2f)', ...
        intact_eval.accuracy, intact_eval.shuffle_accuracy));
    xlim([1 L]);

    Ld = min(L, numel(disrupted.norm));
    subplot('position', slots{4});
    plot(1:Ld, disrupted.norm(1:Ld), 'm', 'linewidth', 1.2);
    ylabel('Norm');
    xlabel('Window');
    title('Uncoupled population on the same running trace');
    xlim([1 Ld]);

    if passed
        status = 'PASS';
    else
        status = 'FAIL';
    end
    set(gcf, 'name', ['Neuron correlation map vs motion state: ' status]);

    out_dir = fileparts(out_png);
    if ~isempty(out_dir) && exist(out_dir, 'dir') ~= 7
        mkdir(out_dir);
    end
    print(out_png, '-dpng', '-r120');
    close all;
end
