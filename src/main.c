#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <sys/time.h>

#include "/usr/local/cuda-12.8/include/cuda_runtime.h"

#include "engine.h"
#include "types.h"

#define MAIN_MAX_RESULTS 32
#define LINE_BUF_SIZE 4096
#define MAX_BATCH_SIZE 64

typedef struct {
    char *path;
    int   seq_id;
} AudioRequest;

/* ------------------------------------------------------------------ */
/*  Audio loading (unchanged from one-shot mode)                      */
/* ------------------------------------------------------------------ */

static int has_suffix(const char *path, const char *suffix) {
    size_t n = strlen(path);
    size_t m = strlen(suffix);
    return n >= m && strcmp(path + n - m, suffix) == 0;
}

static int load_pcm_f32(const char *audio_path, float **pcm_out, int *num_samples_out) {
    FILE *f = fopen(audio_path, "rb");
    long audio_len;
    int num_samples;
    float *pcm;

    if (!f) {
        fprintf(stderr, "ERROR: Cannot open audio file: %s\n", audio_path);
        return -1;
    }

    fseek(f, 0, SEEK_END);
    audio_len = ftell(f);
    fseek(f, 0, SEEK_SET);

    num_samples = (int)(audio_len / (long)sizeof(float));
    pcm = malloc((size_t)num_samples * sizeof(float));
    if (!pcm) {
        fprintf(stderr, "ERROR: Failed to allocate PCM buffer\n");
        fclose(f);
        return -1;
    }

    if (fread(pcm, sizeof(float), (size_t)num_samples, f) != (size_t)num_samples) {
        fprintf(stderr, "ERROR: Failed to read PCM data\n");
        free(pcm);
        fclose(f);
        return -1;
    }
    fclose(f);

    *pcm_out = pcm;
    *num_samples_out = num_samples;
    return 0;
}

static int decode_audio_with_ffmpeg(const char *audio_path, float **pcm_out, int *num_samples_out) {
    char cmd[2048];
    FILE *pipe;
    float *pcm = NULL;
    size_t cap = 0;
    size_t len = 0;

    snprintf(cmd, sizeof(cmd),
             "ffmpeg -v error -i \"%s\" -f f32le -ac 1 -ar 16000 -",
             audio_path);
    pipe = popen(cmd, "r");
    if (!pipe) {
        fprintf(stderr, "ERROR: Failed to start ffmpeg for audio decode\n");
        return -1;
    }

    for (;;) {
        if (len == cap) {
            size_t new_cap = cap ? cap * 2 : 65536;
            float *new_pcm = realloc(pcm, new_cap * sizeof(float));
            if (!new_pcm) {
                fprintf(stderr, "ERROR: Failed to grow PCM buffer\n");
                free(pcm);
                pclose(pipe);
                return -1;
            }
            pcm = new_pcm;
            cap = new_cap;
        }

        {
            size_t n = fread(pcm + len, sizeof(float), cap - len, pipe);
            len += n;
            if (n == 0) {
                if (feof(pipe)) break;
                if (ferror(pipe)) {
                    fprintf(stderr, "ERROR: Failed while reading decoded audio\n");
                    free(pcm);
                    pclose(pipe);
                    return -1;
                }
            }
        }
    }

    if (pclose(pipe) != 0) {
        fprintf(stderr, "ERROR: ffmpeg decode failed for: %s\n", audio_path);
        free(pcm);
        return -1;
    }

    *pcm_out = pcm;
    *num_samples_out = (int)len;
    return 0;
}

static int load_audio_file(const char *audio_path, float **pcm_out, int *num_samples_out) {
    return has_suffix(audio_path, ".mp3")
               ? decode_audio_with_ffmpeg(audio_path, pcm_out, num_samples_out)
               : load_pcm_f32(audio_path, pcm_out, num_samples_out);
}

static int load_mel_filters(Engine *eng, const char *mel_filters_path) {
    FILE *mf = fopen(mel_filters_path, "rb");
    long mf_len;
    int mel_rows;
    float *mel_host;

    if (!mf) {
        fprintf(stderr, "ERROR: Cannot open mel filters: %s\n", mel_filters_path);
        return -1;
    }

    fseek(mf, 0, SEEK_END);
    mf_len = ftell(mf);
    fseek(mf, 0, SEEK_SET);

    mel_rows = (int)(mf_len / (long)sizeof(float) / 128L);
    mel_host = malloc((size_t)mf_len);
    if (!mel_host) {
        fclose(mf);
        fprintf(stderr, "ERROR: Failed to allocate mel filter host buffer\n");
        return -1;
    }
    if (fread(mel_host, 1, (size_t)mf_len, mf) != (size_t)mf_len) {
        fclose(mf);
        free(mel_host);
        fprintf(stderr, "ERROR: Failed to read mel filters\n");
        return -1;
    }
    fclose(mf);

    cudaMalloc(&eng->mel_filters.data, (size_t)mf_len);
    cudaMemcpy(eng->mel_filters.data, mel_host, (size_t)mf_len, cudaMemcpyHostToDevice);
    free(mel_host);

    eng->mel_filters.dtype = DTYPE_FP32;
    eng->mel_filters.ndim = 2;
    eng->mel_filters.shape[0] = mel_rows;
    eng->mel_filters.shape[1] = 128;
    eng->mel_filters.nbytes = (size_t)mf_len;
    return 0;
}

/* ------------------------------------------------------------------ */
/*  One-shot CLI mode (backward compatibility)                        */
/* ------------------------------------------------------------------ */

static void usage(const char *prog) {
    fprintf(stderr, "Usage:\n");
    fprintf(stderr, "  Daemon mode (stdin/stdout):\n");
    fprintf(stderr, "    %s --daemon\n", prog);
    fprintf(stderr, "  One-shot mode (CLI):\n");
    fprintf(stderr, "    %s --model DIR --audio FILE [--audio FILE ...] --mel-filters FILE\n", prog);
    exit(1);
}

static int run_oneshot(int argc, char *argv[]) {
    const char *model_dir = NULL;
    const char *mel_filters_path = NULL;
    const char **audio_paths = NULL;
    int num_audio_paths = 0;
    int audio_capacity = 0;
    Engine eng;

    memset(&eng, 0, sizeof(Engine));

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (strcmp(argv[i], "--audio") == 0 && i + 1 < argc) {
            if (num_audio_paths == audio_capacity) {
                int new_capacity = audio_capacity ? audio_capacity * 2 : 4;
                const char **new_audio_paths = realloc(audio_paths, (size_t)new_capacity * sizeof(char *));
                if (!new_audio_paths) {
                    free(audio_paths);
                    fprintf(stderr, "ERROR: Failed to grow audio path list\n");
                    return 1;
                }
                audio_paths = new_audio_paths;
                audio_capacity = new_capacity;
            }
            audio_paths[num_audio_paths++] = argv[++i];
        } else if (strcmp(argv[i], "--mel-filters") == 0 && i + 1 < argc) {
            mel_filters_path = argv[++i];
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            free(audio_paths);
            usage(argv[0]);
        }
    }

    if (!model_dir || num_audio_paths == 0 || !mel_filters_path) {
        free(audio_paths);
        usage(argv[0]);
    }

    if (engine_init(&eng, model_dir) != 0) {
        fprintf(stderr, "ERROR: Failed to initialize engine\n");
        free(audio_paths);
        return 1;
    }

    if (load_mel_filters(&eng, mel_filters_path) != 0) {
        engine_free(&eng);
        free(audio_paths);
        return 1;
    }

    {
        struct timeval t_start, t_end;
        double infer_ms;
        AudioRequest *requests = calloc((size_t)num_audio_paths, sizeof(AudioRequest));
        char **texts_by_seq_id = calloc((size_t)eng.max_seqs, sizeof(char *));
        int submitted = 0;

        if (!requests || !texts_by_seq_id) {
            fprintf(stderr, "ERROR: Failed to allocate multi-audio request state\n");
            free(requests);
            free(texts_by_seq_id);
            engine_free(&eng);
            free(audio_paths);
            return 1;
        }

        gettimeofday(&t_start, NULL);

        for (int i = 0; i < num_audio_paths; i++) {
            float *pcm = NULL;
            int num_samples = 0;
            int seq_id;

            if (load_audio_file(audio_paths[i], &pcm, &num_samples) != 0) {
                for (int j = 0; j < eng.max_seqs; j++) free(texts_by_seq_id[j]);
                free(requests);
                free(texts_by_seq_id);
                engine_free(&eng);
                free(audio_paths);
                return 1;
            }

            seq_id = engine_submit(&eng, pcm, num_samples);
            free(pcm);
            if (seq_id < 0) {
                fprintf(stderr, "ERROR: Failed to submit audio: %s\n", audio_paths[i]);
                for (int j = 0; j < eng.max_seqs; j++) free(texts_by_seq_id[j]);
                free(requests);
                free(texts_by_seq_id);
                engine_free(&eng);
                free(audio_paths);
                return 1;
            }

            requests[i].path = (char *)audio_paths[i];
            requests[i].seq_id = seq_id;
            submitted++;
        }

        while (submitted > 0) {
            EngineResult results[MAIN_MAX_RESULTS];
            int n_results = 0;
            int finished = engine_step(&eng, results, &n_results, MAIN_MAX_RESULTS);

            for (int i = 0; i < n_results; i++) {
                if (results[i].seq_id >= 0 && results[i].seq_id < eng.max_seqs) {
                    texts_by_seq_id[results[i].seq_id] = results[i].text;
                    submitted--;
                } else {
                    free(results[i].text);
                }
            }

            if (finished) break;
        }

        gettimeofday(&t_end, NULL);
        infer_ms = (t_end.tv_sec - t_start.tv_sec) * 1000.0 +
                   (t_end.tv_usec - t_start.tv_usec) / 1000.0;
        fprintf(stderr, "INFER_TIME: %.1f ms (%d samples, %.2f ms/sample)\n",
                infer_ms, num_audio_paths, infer_ms / num_audio_paths);

        for (int i = 0; i < num_audio_paths; i++) {
            int seq_id = requests[i].seq_id;
            const char *text = (seq_id >= 0 && seq_id < eng.max_seqs && texts_by_seq_id[seq_id])
                                   ? texts_by_seq_id[seq_id]
                                   : "";
            printf("%s: %s\n", requests[i].path, text);
        }

        for (int i = 0; i < eng.max_seqs; i++) free(texts_by_seq_id[i]);
        free(requests);
        free(texts_by_seq_id);
    }

    engine_free(&eng);
    free(audio_paths);
    return 0;
}

/* ------------------------------------------------------------------ */
/*  Daemon mode: load once, process batches via stdin/stdout          */
/*                                                                    */
/*  Protocol:                                                         */
/*    stdin  → LOAD <model_dir>                                       */
/*    stdin  → MEL <mel_filters_path>                                 */
/*    stdin  → BATCH <n_samples>                                      */
/*    stdin  → <path_0>  (one per line)                               */
/*    stdin  → ...                                                    */
/*    stdin  → RUN                                                    */
/*    stdout ← <path>: <text>  (one per sample, submission order)    */
/*    stdout ← INFER_TIME: xxx ms (n samples, xxx ms/sample)         */
/*    stdout ← READY                                                  */
/*    stdin  → QUIT                                                   */
/*                                                                    */
/*  Errors go to stderr, followed by READY on stdout.                 */
/* ------------------------------------------------------------------ */

static char *read_line(void) {
    static char buf[LINE_BUF_SIZE];
    if (!fgets(buf, sizeof(buf), stdin)) return NULL;
    /* strip trailing newline */
    size_t len = strlen(buf);
    if (len > 0 && buf[len - 1] == '\n') buf[len - 1] = '\0';
    if (len > 1 && buf[len - 2] == '\r') buf[len - 2] = '\0';
    return buf;
}

static int run_daemon(void) {
    Engine eng;
    int engine_loaded = 0;
    char *line;

    /* Reusable batch state (avoid per-batch malloc) */
    AudioRequest requests[MAX_BATCH_SIZE];
    char *paths[MAX_BATCH_SIZE];
    int batch_count = 0;

    memset(&eng, 0, sizeof(Engine));
    memset(requests, 0, sizeof(requests));
    memset(paths, 0, sizeof(paths));

    /* Flush stdout immediately for line-based protocol */
    setvbuf(stdout, NULL, _IOLBF, 0);
    setvbuf(stderr, NULL, _IOLBF, 0);

    while ((line = read_line()) != NULL) {
        /* Skip empty lines */
        if (line[0] == '\0') continue;

        if (strncmp(line, "LOAD ", 5) == 0) {
            const char *model_dir = line + 5;
            if (engine_loaded) {
                engine_free(&eng);
                memset(&eng, 0, sizeof(Engine));
                engine_loaded = 0;
            }
            if (engine_init(&eng, model_dir) != 0) {
                fprintf(stderr, "ERROR: engine_init failed for %s\n", model_dir);
                printf("READY\n");
                continue;
            }
            engine_loaded = 1;
            printf("READY\n");

        } else if (strncmp(line, "MEL ", 4) == 0) {
            if (!engine_loaded) {
                fprintf(stderr, "ERROR: LOAD must be called before MEL\n");
                printf("READY\n");
                continue;
            }
            if (load_mel_filters(&eng, line + 4) != 0) {
                fprintf(stderr, "ERROR: load_mel_filters failed\n");
                printf("READY\n");
                continue;
            }
            printf("READY\n");

        } else if (strncmp(line, "BATCH ", 6) == 0) {
            batch_count = atoi(line + 6);
            if (batch_count <= 0 || batch_count > MAX_BATCH_SIZE) {
                fprintf(stderr, "ERROR: BATCH count %d out of range [1, %d]\n",
                        batch_count, MAX_BATCH_SIZE);
                batch_count = 0;
                printf("READY\n");
                continue;
            }
            /* Read exactly batch_count path lines */
            for (int i = 0; i < batch_count; i++) {
                char *path_line = read_line();
                if (!path_line) {
                    fprintf(stderr, "ERROR: EOF while reading batch paths\n");
                    batch_count = 0;
                    printf("READY\n");
                    goto next_cmd;
                }
                if (paths[i]) free(paths[i]);
                paths[i] = strdup(path_line);
                if (!paths[i]) {
                    fprintf(stderr, "ERROR: strdup failed\n");
                    batch_count = 0;
                    printf("READY\n");
                    goto next_cmd;
                }
            }
            /* batch_count paths stored, waiting for RUN */
            continue;

        } else if (strcmp(line, "RUN") == 0) {
            if (!engine_loaded || batch_count == 0) {
                fprintf(stderr, "ERROR: LOAD + BATCH required before RUN\n");
                printf("READY\n");
                continue;
            }

            {
                struct timeval t_start, t_end;
                double infer_ms;
                char **texts_by_seq_id = calloc((size_t)eng.max_seqs, sizeof(char *));
                int submitted = 0;

                if (!texts_by_seq_id) {
                    fprintf(stderr, "ERROR: alloc failed\n");
                    printf("READY\n");
                    batch_count = 0;
                    goto next_cmd;
                }

                gettimeofday(&t_start, NULL);

                /* Submit all sequences */
                for (int i = 0; i < batch_count; i++) {
                    float *pcm = NULL;
                    int num_samples = 0;
                    int seq_id;

                    if (load_audio_file(paths[i], &pcm, &num_samples) != 0) {
                        fprintf(stderr, "ERROR: Failed to load %s\n", paths[i]);
                        /* Submit a dummy empty PCM so count stays consistent */
                        float dummy = 0.0f;
                        seq_id = engine_submit(&eng, &dummy, 1);
                        requests[i].path = paths[i];
                        requests[i].seq_id = seq_id;
                        if (seq_id >= 0) submitted++;
                        continue;
                    }

                    seq_id = engine_submit(&eng, pcm, num_samples);
                    free(pcm);
                    if (seq_id < 0) {
                        fprintf(stderr, "ERROR: Failed to submit %s\n", paths[i]);
                        continue;
                    }
                    requests[i].path = paths[i];
                    requests[i].seq_id = seq_id;
                    submitted++;
                }

                /* Step until all sequences finish */
                while (submitted > 0) {
                    EngineResult results[MAIN_MAX_RESULTS];
                    int n_results = 0;
                    int finished = engine_step(&eng, results, &n_results, MAIN_MAX_RESULTS);

                    for (int i = 0; i < n_results; i++) {
                        if (results[i].seq_id >= 0 && results[i].seq_id < eng.max_seqs) {
                            texts_by_seq_id[results[i].seq_id] = results[i].text;
                            submitted--;
                        } else {
                            free(results[i].text);
                        }
                    }
                    if (finished) break;
                }

                gettimeofday(&t_end, NULL);
                infer_ms = (t_end.tv_sec - t_start.tv_sec) * 1000.0 +
                           (t_end.tv_usec - t_start.tv_usec) / 1000.0;

                /* Output results in submission order */
                for (int i = 0; i < batch_count; i++) {
                    int seq_id = requests[i].seq_id;
                    const char *text = (seq_id >= 0 && seq_id < eng.max_seqs && texts_by_seq_id[seq_id])
                                           ? texts_by_seq_id[seq_id]
                                           : "[ERROR]";
                    printf("%s: %s\n", requests[i].path, text);
                }

                printf("INFER_TIME: %.1f ms (%d samples, %.2f ms/sample)\n",
                       infer_ms, batch_count, infer_ms / batch_count);
                printf("READY\n");

                engine_reset_batch(&eng);

                for (int i = 0; i < eng.max_seqs; i++) free(texts_by_seq_id[i]);
                free(texts_by_seq_id);
            }

            batch_count = 0;

        } else if (strcmp(line, "QUIT") == 0) {
            break;

        } else {
            fprintf(stderr, "ERROR: Unknown command: %s\n", line);
            printf("READY\n");
        }

next_cmd:
        continue;
    }

    /* Cleanup */
    if (engine_loaded) engine_free(&eng);
    for (int i = 0; i < MAX_BATCH_SIZE; i++) {
        if (paths[i]) free(paths[i]);
    }

    return 0;
}

/* ------------------------------------------------------------------ */
/*  Entry point                                                       */
/* ------------------------------------------------------------------ */

int main(int argc, char *argv[]) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--daemon") == 0) {
            return run_daemon();
        }
    }

    /* One-shot mode (CLI, default) */
    return run_oneshot(argc, argv);
}
