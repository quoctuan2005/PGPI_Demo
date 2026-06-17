document.addEventListener('DOMContentLoaded', () => {
    const runBtn = document.getElementById('runBtn');
    const userIdInput = document.getElementById('userId');
    const errorMsg = document.getElementById('errorMsg');
    const resultCard = document.getElementById('resultCard');
    const btnText = document.getElementById('btnText');
    const loadingSpinner = document.getElementById('loadingSpinner');

    // UI Elements
    const predGender = document.getElementById('predGender');
    const predConf = document.getElementById('predConf');
    const actualGender = document.getElementById('actualGender');
    const topUsersList = document.getElementById('topUsersList');
    const graphFrame = document.getElementById('graphFrame');
    const graphPlaceholder = document.getElementById('graphPlaceholder');
    const researchDashboard = document.getElementById('researchDashboard');
    const bLimit = document.getElementById('bLimit');
    const bActual = document.getElementById('bActual');
    const bCollected = document.getElementById('bCollected');
    const budgetBar = document.getElementById('budgetBar');
    const budgetUsageTxt = document.getElementById('budgetUsageTxt');
    const weightPills = document.getElementById('weightPills');
    const iterationTerminal = document.getElementById('iterationTerminal');
    const tableSection = document.getElementById('tableSection');
    const breakdownTableBody = document.getElementById('breakdownTableBody');

    runBtn.addEventListener('click', async () => {
        const userId = userIdInput.value.trim();
        if (userId === '') return;

        // UI Loading State
        runBtn.disabled = true;
        btnText.textContent = 'Processing...';
        loadingSpinner.classList.remove('hidden');
        errorMsg.classList.add('hidden');

        try {
            const response = await fetch('/api/infer', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ user_id: userId })
            });

            // Check if response is not OK and try to parse JSON error
            let data;
            const contentType = response.headers.get("content-type");
            if (contentType && contentType.indexOf("application/json") !== -1) {
                data = await response.json();
                if (!response.ok || (data.error && !data.prediction)) {
                    throw new Error(data.error || "Unknown server error." + (data.trace ? "\nTrace: " + data.trace : ""));
                }
            } else {
                const text = await response.text();
                throw new Error("Server returned non-JSON response: " + text.slice(0, 100));
            }

            // Update UI
            updateResults(data);

        } catch (error) {
            console.error(error);
            errorMsg.textContent = error.message;
            errorMsg.classList.remove('hidden');
        } finally {
            // Restore UI
            runBtn.disabled = false;
            btnText.textContent = 'Run Inference';
            loadingSpinner.classList.add('hidden');
        }
    });

    function updateResults(data) {
        // Show result card and dashboard
        resultCard.classList.remove('hidden');
        researchDashboard.classList.remove('hidden');
        tableSection.classList.remove('hidden');

        // Update basic info
        predGender.textContent = data.prediction;

        // Color code based on gender
        predGender.style.background = 'none';
        predGender.style.webkitBackgroundClip = 'initial';
        if (data.prediction === 'Male') {
            predGender.style.color = 'var(--primary)';
        } else if (data.prediction === 'Female') {
            predGender.style.color = 'var(--danger)';
        } else {
            predGender.style.color = 'var(--text-muted)';
        }

        predConf.textContent = (data.confidence * 100).toFixed(1) + '%';
        actualGender.textContent = data.real_gender;

        // Highlight actual if it matches
        if (data.prediction === data.real_gender) {
            actualGender.style.color = 'var(--success)';
        } else {
            actualGender.style.color = 'var(--danger)';
        }

        // Populate top users
        topUsersList.innerHTML = '';
        data.top_similar.forEach(u => {
            const li = document.createElement('li');
            li.className = 'user-item';

            const genderClass = u.gender.toLowerCase();
            const avatarTxt = u.gender === 'Male' ? 'M' : 'F';

            li.innerHTML = `
                <div class="u-info">
                    <div class="u-avatar ${genderClass}">${avatarTxt}</div>
                    <div>
                        <div style="font-weight: 600; font-size: 0.95rem;">User ${u.id}</div>
                        <div style="font-size: 0.75rem; color: var(--text-muted);">
                            Interests: ${u.common_interests.length > 0 ? u.common_interests.slice(0, 2).join(', ') + (u.common_interests.length > 2 ? '...' : '') : 'None'}
                            &bull;
                        </div>
                    </div>
                </div>
                <div class="u-sim">${(u.sim * 100).toFixed(0)}%</div>
            `;
            topUsersList.appendChild(li);
        });

        // Populate Dashboard
        // 1. Budget
        if (data.crawl_stats) {
            bLimit.textContent = data.crawl_stats.budget;
            bActual.textContent = data.crawl_stats.actual;
            bCollected.textContent = data.crawl_stats.collected;
            // Delay width to allow CSS transition to animate
            setTimeout(() => {
                budgetBar.style.width = data.crawl_stats.usage + '%';
            }, 100);
            budgetUsageTxt.textContent = data.crawl_stats.usage + '%';
        }

        // 2. Fact Prioritization
        weightPills.innerHTML = '';
        if (data.dynamic_weights) {
            // Sort by weight descending
            const sortedWeights = Object.entries(data.dynamic_weights).sort((a, b) => b[1] - a[1]);
            sortedWeights.forEach(([interest, weight]) => {
                const pill = document.createElement('div');
                pill.className = 'wpill';
                // Higher weight = more opaque
                const opacity = Math.max(0.3, weight);
                pill.style.borderColor = `rgba(255, 255, 255, ${opacity})`;
                pill.innerHTML = `${interest} <span style="opacity: ${opacity};">${weight.toFixed(3)}</span>`;
                weightPills.appendChild(pill);
            });
        }

        // 3. Iterative Propagation
        iterationTerminal.innerHTML = '';
        if (data.iteration_logs) {
            data.iteration_logs.forEach(log => {
                const line = document.createElement('div');
                line.className = 'term-line';
                line.innerHTML = `> Iteration ${log.iteration}: Target Prob = [<span class="term-male">M: ${(log.male_prob).toFixed(3)}</span>, <span class="term-female">F: ${(log.female_prob).toFixed(3)}</span>]`;
                iterationTerminal.appendChild(line);
            });
            // Final convergence line
            const final = document.createElement('div');
            final.className = 'term-line';
            const winner = data.prediction === 'Male' ? 'term-male' : 'term-female';
            final.innerHTML = `> <strong>Converged</strong>: Predicted <span class="${winner}">${data.prediction}</span>`;
            iterationTerminal.appendChild(final);
        }

        // 4. Detail Table
        breakdownTableBody.innerHTML = '';
        if (data.all_neighbors) {
            data.all_neighbors.forEach(n => {
                const tr = document.createElement('tr');
                const gClass = n.gender === 'Male' ? 'gender-male' : 'gender-female';
                tr.innerHTML = `
                    <td>User ${n.id}</td>
                    <td class="${gClass}">${n.gender}</td>
                    <td>${n.common_friends}</td>
                    <td><span style="font-size: 0.8rem; color: var(--text-muted);">${n.common_interests.join(', ') || '-'}</span></td>
                    <td>${n.friend_sim.toFixed(3)}</td>
                    <td>${n.interest_sim.toFixed(3)}</td>
                    <td class="sim-score">${n.sim.toFixed(3)}</td>
                `;
                breakdownTableBody.appendChild(tr);
            });
        }

        // Load graph (using raw HTML directly for serverless support)
        graphPlaceholder.classList.add('hidden');
        graphFrame.srcdoc = data.graph_html;
        setTimeout(() => {
            graphFrame.style.opacity = '1';
        }, 200);
    }
});
