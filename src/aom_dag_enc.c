/*
 * aom_dag_enc.c - Standard AV1 Real-Time Multi-Reference DAG-GoP Encoder
 *
 * Uses libaom AV1E_SET_SVC_REF_FRAME_CONFIG to enforce strict per-branch
 * reference buffer isolation across 5 closed-GoP topologies:
 *   ippp, svc_l1t2, dual_dag, tri_dag, quad_dag.
 */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aom/aom_encoder.h"
#include "aom/aomcx.h"

typedef enum {
  TOPO_IPPP = 0,
  TOPO_SVC_L1T2 = 1,
  TOPO_DUAL_DAG = 2,
  TOPO_TRI_DAG = 3,
  TOPO_QUAD_DAG = 4
} topology_t;

typedef struct {
  const char *input_path;
  const char *output_path;
  const char *meta_path;
  const char *topo_name;
  topology_t topo;
  int gop;
  int cq;
  int cpu_used;
  int threads;
} cli_args_t;

static void write_le16(uint8_t *dst, uint16_t v) {
  dst[0] = (uint8_t)(v & 0xff);
  dst[1] = (uint8_t)((v >> 8) & 0xff);
}

static void write_le32(uint8_t *dst, uint32_t v) {
  dst[0] = (uint8_t)(v & 0xff);
  dst[1] = (uint8_t)((v >> 8) & 0xff);
  dst[2] = (uint8_t)((v >> 16) & 0xff);
  dst[3] = (uint8_t)((v >> 24) & 0xff);
}

static void write_le64(uint8_t *dst, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    dst[i] = (uint8_t)((v >> (8 * i)) & 0xff);
  }
}

static void write_ivf_file_header(FILE *fp, uint16_t width, uint16_t height,
                                  uint32_t fps_num, uint32_t fps_den,
                                  uint32_t num_frames) {
  uint8_t hdr[32];
  memset(hdr, 0, sizeof(hdr));
  memcpy(hdr + 0, "DKIF", 4);
  write_le16(hdr + 4, 0);
  write_le16(hdr + 6, 32);
  memcpy(hdr + 8, "AV01", 4);
  write_le16(hdr + 12, width);
  write_le16(hdr + 14, height);
  write_le32(hdr + 16, fps_num);
  write_le32(hdr + 20, fps_den);
  write_le32(hdr + 24, num_frames);
  write_le32(hdr + 28, 0);
  if (fwrite(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
    fprintf(stderr, "ERROR: failed to write IVF file header\n");
    exit(1);
  }
}

static void write_ivf_frame_header(FILE *fp, uint32_t byte_size, uint64_t pts) {
  uint8_t hdr[12];
  write_le32(hdr + 0, byte_size);
  write_le64(hdr + 4, pts);
  if (fwrite(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
    fprintf(stderr, "ERROR: failed to write IVF frame header\n");
    exit(1);
  }
}

static int parse_topology(const char *s, topology_t *out) {
  if (strcmp(s, "ippp") == 0) {
    *out = TOPO_IPPP;
    return 0;
  }
  if (strcmp(s, "svc_l1t2") == 0) {
    *out = TOPO_SVC_L1T2;
    return 0;
  }
  if (strcmp(s, "dual_dag") == 0) {
    *out = TOPO_DUAL_DAG;
    return 0;
  }
  if (strcmp(s, "tri_dag") == 0) {
    *out = TOPO_TRI_DAG;
    return 0;
  }
  if (strcmp(s, "quad_dag") == 0) {
    *out = TOPO_QUAD_DAG;
    return 0;
  }
  return -1;
}

static void print_usage(const char *prog) {
  fprintf(stderr,
          "Usage: %s --input <in.y4m> --output <out.ivf> --meta <out_meta.jsonl>\n"
          "          --topology <ippp|svc_l1t2|dual_dag|tri_dag|quad_dag>\n"
          "          --gop <int> --cq <int> --cpu-used <int> --threads <int>\n",
          prog);
}

static int parse_args(int argc, char **argv, cli_args_t *args) {
  memset(args, 0, sizeof(*args));
  args->gop = 60;
  args->cq = 36;
  args->cpu_used = 8;
  args->threads = 8;

  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--input") == 0 && i + 1 < argc) {
      args->input_path = argv[++i];
    } else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
      args->output_path = argv[++i];
    } else if (strcmp(argv[i], "--meta") == 0 && i + 1 < argc) {
      args->meta_path = argv[++i];
    } else if (strcmp(argv[i], "--topology") == 0 && i + 1 < argc) {
      args->topo_name = argv[++i];
    } else if (strcmp(argv[i], "--gop") == 0 && i + 1 < argc) {
      args->gop = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--cq") == 0 && i + 1 < argc) {
      args->cq = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--cpu-used") == 0 && i + 1 < argc) {
      args->cpu_used = atoi(argv[++i]);
    } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
      args->threads = atoi(argv[++i]);
    } else {
      fprintf(stderr, "ERROR: unknown or incomplete option: %s\n", argv[i]);
      return -1;
    }
  }

  if (!args->input_path || !args->output_path || !args->meta_path || !args->topo_name) {
    fprintf(stderr, "ERROR: missing required arguments\n");
    return -1;
  }
  if (parse_topology(args->topo_name, &args->topo) != 0) {
    fprintf(stderr, "ERROR: invalid topology '%s'\n", args->topo_name);
    return -1;
  }
  if (args->gop <= 0 || args->cq < 0 || args->cq > 63 || args->cpu_used < 0 ||
      args->cpu_used > 10 || args->threads <= 0) {
    fprintf(stderr, "ERROR: invalid numeric argument(s)\n");
    return -1;
  }
  return 0;
}

static int read_line(FILE *fp, char *buf, size_t cap) {
  size_t len = 0;
  int ch;
  while ((ch = fgetc(fp)) != EOF) {
    if (ch == '\n') {
      buf[len] = '\0';
      return 1;
    }
    if (len + 1 < cap) {
      buf[len++] = (char)ch;
    }
  }
  if (len == 0) {
    return 0;
  }
  buf[len] = '\0';
  return 1;
}

static int parse_y4m_header(FILE *fp, int *width, int *height,
                            uint32_t *fps_num, uint32_t *fps_den) {
  char line[4096];
  if (read_line(fp, line, sizeof(line)) <= 0) {
    fprintf(stderr, "ERROR: failed to read Y4M header\n");
    return -1;
  }
  if (strncmp(line, "YUV4MPEG2", 9) != 0) {
    fprintf(stderr, "ERROR: input is not YUV4MPEG2: '%s'\n", line);
    return -1;
  }

  *width = 0;
  *height = 0;
  *fps_num = 30;
  *fps_den = 1;

  char *saveptr = NULL;
  char *tok = strtok_r(line + 9, " \t\r", &saveptr);
  while (tok != NULL) {
    if (tok[0] == 'W') {
      *width = atoi(tok + 1);
    } else if (tok[0] == 'H') {
      *height = atoi(tok + 1);
    } else if (tok[0] == 'F') {
      unsigned int fn = 0, fd = 0;
      if (sscanf(tok + 1, "%u:%u", &fn, &fd) == 2 && fn > 0 && fd > 0) {
        *fps_num = fn;
        *fps_den = fd;
      }
    } else if (tok[0] == 'I') {
      if (tok[1] != 'p') {
        fprintf(stderr, "ERROR: only progressive Y4M is supported (got %s)\n", tok);
        return -1;
      }
    } else if (tok[0] == 'C') {
      if (strncmp(tok + 1, "420", 3) != 0) {
        fprintf(stderr, "ERROR: only 4:2:0 8-bit Y4M is supported (got %s)\n", tok);
        return -1;
      }
      if (strstr(tok + 1, "p10") || strstr(tok + 1, "p12") || strstr(tok + 1, "p16")) {
        fprintf(stderr, "ERROR: high bit-depth Y4M not supported (got %s)\n", tok);
        return -1;
      }
    }
    tok = strtok_r(NULL, " \t\r", &saveptr);
  }

  if (*width <= 0 || *height <= 0 || (*width % 2) != 0 || (*height % 2) != 0) {
    fprintf(stderr, "ERROR: invalid or odd Y4M dimensions %dx%d\n", *width, *height);
    return -1;
  }
  return 0;
}

static int read_y4m_plane(FILE *fp, uint8_t *dst, int stride, int w, int h) {
  for (int y = 0; y < h; ++y) {
    size_t got = fread(dst + (size_t)y * (size_t)stride, 1, (size_t)w, fp);
    if (got != (size_t)w) {
      return -1;
    }
  }
  return 0;
}

static int read_y4m_frame(FILE *fp, aom_image_t *img, int width, int height) {
  char line[1024];
  int rc = read_line(fp, line, sizeof(line));
  if (rc == 0) {
    return 0;  // clean EOF
  }
  if (strncmp(line, "FRAME", 5) != 0) {
    fprintf(stderr, "ERROR: expected Y4M FRAME marker, got '%s'\n", line);
    return -1;
  }
  if (read_y4m_plane(fp, img->planes[AOM_PLANE_Y], img->stride[AOM_PLANE_Y],
                     width, height) != 0 ||
      read_y4m_plane(fp, img->planes[AOM_PLANE_U], img->stride[AOM_PLANE_U],
                     width / 2, height / 2) != 0 ||
      read_y4m_plane(fp, img->planes[AOM_PLANE_V], img->stride[AOM_PLANE_V],
                     width / 2, height / 2) != 0) {
    fprintf(stderr, "ERROR: truncated Y4M frame payload\n");
    return -1;
  }
  return 1;
}

static void compute_frame_dag_schedule(topology_t topo, int t, int gop,
                                       int *is_kf, int *branch_id,
                                       int *parent_frame, int *ref_slot,
                                       int *refresh_slot) {
  int p = t % gop;
  if (p == 0) {
    *is_kf = 1;
    *branch_id = -1;
    *parent_frame = -1;
    *ref_slot = -1;
    *refresh_slot = 255;  // all 8 slots refreshed
    return;
  }

  *is_kf = 0;
  switch (topo) {
    case TOPO_IPPP:
      *branch_id = 0;
      *parent_frame = t - 1;
      *ref_slot = 0;
      *refresh_slot = 0;
      break;
    case TOPO_SVC_L1T2:
      if ((p % 2) == 0) {
        *branch_id = 0;
        *parent_frame = t - 2;
        *ref_slot = 0;
        *refresh_slot = 0;
      } else {
        *branch_id = 1;
        *parent_frame = t - 1;
        *ref_slot = 0;
        *refresh_slot = -1;  // non-referenced enhancement leaf
      }
      break;
    case TOPO_DUAL_DAG: {
      int b = (p - 1) % 2;
      *branch_id = b;
      *ref_slot = b;
      *refresh_slot = b;
      *parent_frame = (p <= 2) ? (t - p) : (t - 2);
      break;
    }
    case TOPO_TRI_DAG: {
      int b = (p - 1) % 3;
      *branch_id = b;
      *ref_slot = b;
      *refresh_slot = b;
      *parent_frame = (p <= 3) ? (t - p) : (t - 3);
      break;
    }
    case TOPO_QUAD_DAG: {
      int b = (p - 1) % 4;
      *branch_id = b;
      *ref_slot = b;
      *refresh_slot = b;
      *parent_frame = (p <= 4) ? (t - p) : (t - 4);
      break;
    }
  }
}

static void die_aom(aom_codec_ctx_t *codec, const char *msg) {
  const char *detail = codec ? aom_codec_error_detail(codec) : NULL;
  fprintf(stderr, "ERROR: %s: %s%s%s\n", msg,
          codec ? aom_codec_error(codec) : "unknown",
          detail ? " - " : "", detail ? detail : "");
  exit(1);
}

int main(int argc, char **argv) {
  cli_args_t args;
  if (parse_args(argc, argv, &args) != 0) {
    print_usage(argv[0]);
    return 1;
  }

  FILE *fin = fopen(args.input_path, "rb");
  if (!fin) {
    fprintf(stderr, "ERROR: cannot open input '%s': %s\n",
            args.input_path, strerror(errno));
    return 1;
  }

  int width = 0, height = 0;
  uint32_t fps_num = 30, fps_den = 1;
  if (parse_y4m_header(fin, &width, &height, &fps_num, &fps_den) != 0) {
    fclose(fin);
    return 1;
  }

  FILE *fout = fopen(args.output_path, "wb");
  if (!fout) {
    fprintf(stderr, "ERROR: cannot open output '%s': %s\n",
            args.output_path, strerror(errno));
    fclose(fin);
    return 1;
  }

  FILE *fmeta = fopen(args.meta_path, "w");
  if (!fmeta) {
    fprintf(stderr, "ERROR: cannot open meta '%s': %s\n",
            args.meta_path, strerror(errno));
    fclose(fin);
    fclose(fout);
    return 1;
  }

  aom_codec_iface_t *iface = aom_codec_av1_cx();
  aom_codec_enc_cfg_t cfg;
  if (aom_codec_enc_config_default(iface, &cfg, AOM_USAGE_REALTIME) != AOM_CODEC_OK) {
    fprintf(stderr, "ERROR: aom_codec_enc_config_default failed\n");
    return 1;
  }

  cfg.g_w = (unsigned int)width;
  cfg.g_h = (unsigned int)height;
  cfg.g_timebase.num = (int)fps_den;
  cfg.g_timebase.den = (int)fps_num;
  cfg.g_threads = (unsigned int)args.threads;
  cfg.g_lag_in_frames = 0;
  cfg.g_error_resilient = 0;
  cfg.kf_mode = AOM_KF_DISABLED;
  cfg.rc_end_usage = AOM_Q;
  cfg.rc_min_quantizer = (unsigned int)args.cq;
  cfg.rc_max_quantizer = (unsigned int)args.cq;

  aom_codec_ctx_t codec;
  if (aom_codec_enc_init(&codec, iface, &cfg, 0) != AOM_CODEC_OK) {
    die_aom(&codec, "aom_codec_enc_init");
  }

  if (aom_codec_control(&codec, AOME_SET_CPUUSED, args.cpu_used) != AOM_CODEC_OK) {
    die_aom(&codec, "AOME_SET_CPUUSED");
  }
  if (aom_codec_control(&codec, AOME_SET_CQ_LEVEL, (unsigned int)args.cq) != AOM_CODEC_OK) {
    die_aom(&codec, "AOME_SET_CQ_LEVEL");
  }
  if (aom_codec_control(&codec, AV1E_SET_ROW_MT, 1U) != AOM_CODEC_OK) {
    die_aom(&codec, "AV1E_SET_ROW_MT");
  }
  unsigned int tile_cols = (args.threads >= 4) ? 2U : ((args.threads >= 2) ? 1U : 0U);
  if (aom_codec_control(&codec, AV1E_SET_TILE_COLUMNS, tile_cols) != AOM_CODEC_OK) {
    die_aom(&codec, "AV1E_SET_TILE_COLUMNS");
  }
  if (aom_codec_control(&codec, AV1E_SET_ENABLE_ORDER_HINT, 0) != AOM_CODEC_OK) {
    die_aom(&codec, "AV1E_SET_ENABLE_ORDER_HINT");
  }
  if (aom_codec_control(&codec, AV1E_SET_ENABLE_REF_FRAME_MVS, 0) != AOM_CODEC_OK) {
    die_aom(&codec, "AV1E_SET_ENABLE_REF_FRAME_MVS");
  }

  aom_svc_params_t svc_params;
  memset(&svc_params, 0, sizeof(svc_params));
  svc_params.number_spatial_layers = 1;
  svc_params.number_temporal_layers = 1;
  svc_params.scaling_factor_num[0] = 1;
  svc_params.scaling_factor_den[0] = 1;
  svc_params.min_quantizers[0] = args.cq;
  svc_params.max_quantizers[0] = args.cq;
  svc_params.framerate_factor[0] = 1;
  svc_params.layer_target_bitrate[0] = (int)cfg.rc_target_bitrate;
  if (aom_codec_control(&codec, AV1E_SET_SVC_PARAMS, &svc_params) != AOM_CODEC_OK) {
    die_aom(&codec, "AV1E_SET_SVC_PARAMS");
  }

  aom_image_t raw;
  if (!aom_img_alloc(&raw, AOM_IMG_FMT_I420, (unsigned int)width,
                     (unsigned int)height, 64)) {
    fprintf(stderr, "ERROR: aom_img_alloc failed\n");
    return 1;
  }

  write_ivf_file_header(fout, (uint16_t)width, (uint16_t)height,
                        fps_num, fps_den, 0);

  uint32_t frame_count = 0;
  int t = 0;
  while (1) {
    int rr = read_y4m_frame(fin, &raw, width, height);
    if (rr < 0) {
      return 1;
    }
    if (rr == 0) {
      break;
    }

    int is_kf = 0, branch_id = 0, parent_frame = -1, ref_slot = 0, refresh_slot = 0;
    compute_frame_dag_schedule(args.topo, t, args.gop, &is_kf, &branch_id,
                               &parent_frame, &ref_slot, &refresh_slot);

    aom_svc_layer_id_t layer_id = {0, 0};
    if (aom_codec_control(&codec, AV1E_SET_SVC_LAYER_ID, &layer_id) != AOM_CODEC_OK) {
      die_aom(&codec, "AV1E_SET_SVC_LAYER_ID");
    }

    aom_svc_ref_frame_comp_pred_t comp_pred;
    memset(&comp_pred, 0, sizeof(comp_pred));
    if (aom_codec_control(&codec, AV1E_SET_SVC_REF_FRAME_COMP_PRED, &comp_pred) != AOM_CODEC_OK) {
      die_aom(&codec, "AV1E_SET_SVC_REF_FRAME_COMP_PRED");
    }

    aom_svc_ref_frame_config_t ref_cfg;
    memset(&ref_cfg, 0, sizeof(ref_cfg));
    aom_enc_frame_flags_t encode_flags = 0;

    if (is_kf) {
      encode_flags = AOM_EFLAG_FORCE_KF;
      for (int i = 0; i < 7; ++i) {
        ref_cfg.reference[i] = 0;
        ref_cfg.ref_idx[i] = i;
      }
      for (int i = 0; i < 8; ++i) {
        ref_cfg.refresh[i] = 1;
      }
    } else {
      for (int i = 0; i < 7; ++i) {
        ref_cfg.reference[i] = 0;
        ref_cfg.ref_idx[i] = ref_slot;
      }
      ref_cfg.reference[0] = 1;  // LAST_FRAME only
      for (int i = 0; i < 8; ++i) {
        ref_cfg.refresh[i] = 0;
      }
      if (refresh_slot >= 0) {
        ref_cfg.refresh[refresh_slot] = 1;
      }
    }

    if (aom_codec_control(&codec, AV1E_SET_SVC_REF_FRAME_CONFIG, &ref_cfg) != AOM_CODEC_OK) {
      die_aom(&codec, "AV1E_SET_SVC_REF_FRAME_CONFIG");
    }

    if (aom_codec_encode(&codec, &raw, (aom_codec_pts_t)t, 1, encode_flags) != AOM_CODEC_OK) {
      die_aom(&codec, "aom_codec_encode");
    }

    aom_codec_iter_t iter = NULL;
    const aom_codec_cx_pkt_t *pkt = NULL;
    size_t frame_bytes = 0;
    int got_frame_pkt = 0;

    while ((pkt = aom_codec_get_cx_data(&codec, &iter)) != NULL) {
      if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
        int pkt_is_kf = (pkt->data.frame.flags & AOM_FRAME_IS_KEY) != 0;
        if (pkt_is_kf != is_kf) {
          fprintf(stderr,
                  "ERROR: frame %d KF mismatch (expected=%d, actual=%d)\n",
                  t, is_kf, pkt_is_kf);
          return 1;
        }
        write_ivf_frame_header(fout, (uint32_t)pkt->data.frame.sz, (uint64_t)t);
        if (fwrite(pkt->data.frame.buf, 1, pkt->data.frame.sz, fout) != pkt->data.frame.sz) {
          fprintf(stderr, "ERROR: failed to write IVF payload\n");
          return 1;
        }
        frame_bytes += pkt->data.frame.sz;
        got_frame_pkt++;
      }
    }

    if (got_frame_pkt != 1) {
      fprintf(stderr, "ERROR: frame %d emitted %d packets (expected 1)\n", t, got_frame_pkt);
      return 1;
    }

    int g = t / args.gop;
    int p = t % args.gop;
    fprintf(fmeta,
            "{\"frame_idx\": %d, \"gop_id\": %d, \"pos_in_gop\": %d, "
            "\"is_kf\": %s, \"branch_id\": %d, \"parent_frame\": %d, "
            "\"ref_slot\": %d, \"refresh_slot\": %d, \"byte_size\": %zu, \"pts\": %d}\n",
            t, g, p, is_kf ? "true" : "false", branch_id, parent_frame,
            ref_slot, refresh_slot, frame_bytes, t);

    frame_count++;
    t++;
  }

  // Flush encoder
  if (aom_codec_encode(&codec, NULL, -1, 0, 0) != AOM_CODEC_OK) {
    die_aom(&codec, "aom_codec_encode flush");
  }
  aom_codec_iter_t iter = NULL;
  const aom_codec_cx_pkt_t *pkt = NULL;
  while ((pkt = aom_codec_get_cx_data(&codec, &iter)) != NULL) {
    if (pkt->kind == AOM_CODEC_CX_FRAME_PKT) {
      fprintf(stderr, "ERROR: unexpected delayed packet on flush\n");
      return 1;
    }
  }

  // Backfill IVF frame count at byte offset 24
  if (fseek(fout, 24, SEEK_SET) == 0) {
    uint8_t cnt_buf[4];
    write_le32(cnt_buf, frame_count);
    if (fwrite(cnt_buf, 1, 4, fout) != 4) {
      fprintf(stderr, "ERROR: failed to backfill IVF frame count\n");
      return 1;
    }
  }

  aom_img_free(&raw);
  aom_codec_destroy(&codec);
  fclose(fmeta);
  fclose(fout);
  fclose(fin);
  return 0;
}
